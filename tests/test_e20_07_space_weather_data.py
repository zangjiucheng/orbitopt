"""E20-07 space-weather data integration: parse, cache, query, scenarios.

The AC set reads as tests: historical tables parse, validate and query
deterministically with no network (the bundled GFZ cache and a synthetic
one), storm presets drive the E20-04 thermosphere spike (skipped until the
E20-04 tier is installed -- it lives on task branch #526), and every
out-of-range epoch either raises fail-closed or carries its extrapolation
status on the sample. Digest tampering, interpolation rules, order-
independent stochastic draws and the strict-JSON provenance record are
checked directly.
"""

from __future__ import annotations

import fnmatch
import json
import math
import sys
from datetime import date, timedelta

import pytest

from orbitopt.environment import space_weather as sw

ONSET_1989 = sw.row_epoch_mjd2000(date(1989, 3, 13))

_GFZ_STORM_LINE = ("1989 03 13 20891 20891.5 2126  3  6.000  7.667  8.667  8.333  8.333  8.333"
                   "  8.667  9.000   80  179  300  236  236  236  300  400   246 210    256.0"
                   "    253.0 2")


def _gfz_line(y, m, d, kps, ap_daily, f107):
    kp_str = "".join(f" {k:7.3f}" for k in kps)
    ap8 = "".join(" 8" for _ in kps)
    return (f"{y} {m:02d} {d:02d} 44000 44000.5 100 10{kp_str}{ap8}  {ap_daily}  0"
            f"    {f107}    {f107} 2")


def _small_table():
    """Two adjacent days with exactly-known linear/step behaviour."""
    rows = (sw.DailyIndexRow(day=date(2024, 1, 1), f107_sfui=100.0, ap_index=10.0, kp_index=2.0),
            sw.DailyIndexRow(day=date(2024, 1, 2), f107_sfui=200.0, ap_index=30.0, kp_index=4.0))
    return sw.DailyIndexTable(version="test-table-1.0", rows=rows)


class TestParsers:
    def test_gfz_storm_day_parses_to_official_values(self):
        table = sw.parse_gfz_kp_daily("# comment\n" + _GFZ_STORM_LINE + "\n")
        assert len(table.rows) == 1
        row = table.rows[0]
        assert row.day == date(1989, 3, 13)
        assert row.ap_index == 246.0
        assert row.kp_index == pytest.approx(8.125)
        assert row.f107_sfui == 256.0
        assert row.f107a_sfui is None and row.dst_nt is None
        assert row.t_mjd2000 == pytest.approx(ONSET_1989)

    def test_gfz_missing_kp_and_flux_are_none_not_zero(self):
        line = _gfz_line(1980, 1, 1, [-1.0] * 8, 10, -1.0)
        row = sw.parse_gfz_kp_daily(line).rows[0]
        assert row.kp_index is None and row.f107_sfui is None and row.ap_index == 10.0

    def test_gfz_ragged_line_is_parse_error(self):
        with pytest.raises(sw.SpaceWeatherParseError, match="28"):
            sw.parse_gfz_kp_daily("1980 01 01 44000\n")

    def test_swpc_cssi_header_lookup_and_sentinels(self):
        text = ("swpc_date,modified_julian_date,7cm_flux(Day),7cm_flux_81_day_mean,"
                "estimated_ap,ap\n"
                "03/13/89,47582,256.0,207.8,250,246\n"
                "03/14/89,47583,-1,207.7,-1,-1\n")
        table = sw.parse_swpc_cssi_csv(text)
        first, second = table.rows
        assert first.day == date(1989, 3, 13)
        assert first.f107_sfui == 256.0 and first.f107a_sfui == 207.8
        assert first.ap_index == 246.0  # observed ap preferred over estimated_ap
        assert second.f107_sfui is None and second.ap_index is None
        assert second.f107a_sfui == 207.7

    def test_swpc_cssi_ymd_columns_and_fallback_to_estimated_ap(self):
        text = "yr,mo,da,f10.7obs,estimated_ap\n1994,6,4,180.0,32\n"
        row = sw.parse_swpc_cssi_csv(text).rows[0]
        assert row.day == date(1994, 6, 4) and row.ap_index == 32.0

    def test_swpc_cssi_keeps_negative_dst(self):
        text = "date,f107,dst\n1989-03-14,266.7,-589\n1989-03-15,258.5,-1\n1989-03-16,250.0,\n"
        rows = sw.parse_swpc_cssi_csv(text).rows
        assert [row.dst_nt for row in rows] == [-589.0, -1.0, None]

    def test_swpc_cssi_without_any_index_column_fails(self):
        with pytest.raises(sw.SpaceWeatherParseError, match="no index column"):
            sw.parse_swpc_cssi_csv("yr,mo,da,unknown\n1994,6,4,1\n")

    def test_kyoto_dst_daily_means_sorted(self):
        text = ("2003,10,29,00,00,-118\n2003,10,29,00,01,-120\n"
                "2003,11,20,23,59,-383\ncomment line\n")
        table = sw.parse_kyoto_dst_1min(text)
        assert [r.day for r in table.rows] == [date(2003, 10, 29), date(2003, 11, 20)]
        assert table.rows[0].dst_nt == pytest.approx(-119.0)
        assert table.rows[0].f107_sfui is None

    def test_out_of_envelope_value_is_refused_not_stored(self):
        line = _gfz_line(1980, 1, 1, [2.0] * 8, 10, 5000.0)
        with pytest.raises(sw.SpaceWeatherParseError, match="f107_sfui"):
            sw.parse_gfz_kp_daily(line)


class TestDerivedAndMerge:
    def test_f107a_needs_a_full_complete_window(self):
        base = [sw.DailyIndexRow(day=date(2000, 1, 1) + timedelta(days=i), f107_sfui=100.0)
                for i in range(81)]
        filled = sw.centered_rolling_f107a(base)
        assert filled[40].f107a_sfui == pytest.approx(100.0)
        assert filled[0].f107a_sfui is None and filled[80].f107a_sfui is None
        broken = list(base)
        broken[41] = sw.DailyIndexRow(day=broken[41].day, f107_sfui=None)
        filled = sw.centered_rolling_f107a(broken)
        assert filled[40].f107a_sfui is None  # missing day inside window -> no partial mean

    def test_f107a_window_must_be_odd_and_positive(self):
        with pytest.raises(ValueError):
            sw.centered_rolling_f107a([], window=80)

    def test_merge_first_source_wins_per_column(self):
        flux = sw.DailyIndexTable(version="a", rows=(
            sw.DailyIndexRow(day=date(2024, 1, 1), f107_sfui=150.0, f107a_sfui=140.0),))
        dst = sw.DailyIndexTable(version="b", rows=(
            sw.DailyIndexRow(day=date(2024, 1, 1), f107_sfui=999.0, dst_nt=-50.0),))
        merged = sw.merge_daily_index_rows([flux, dst], version="m")
        assert len(merged.rows) == 1
        row = merged.rows[0]
        assert row.f107_sfui == 150.0 and row.dst_nt == -50.0

    def test_table_rejects_unsorted_or_duplicate_days(self):
        rows = [sw.DailyIndexRow(day=date(2024, 1, 2)), sw.DailyIndexRow(day=date(2024, 1, 2))]
        with pytest.raises(sw.SpaceWeatherParseError, match="strictly increase"):
            sw.DailyIndexTable(version="x", rows=tuple(rows))


class TestOfflineCache:
    def _write(self, tmp_path):
        return sw.write_space_weather_cache(
            tmp_path / "cache-1", _small_table(), source_name="unit-test",
            source_url="file://fixture", source_license="CC0",
            retrieved_utc="2026-01-01T00:00:00Z", source_sha256="0" * 64)

    def test_cache_roundtrip_is_lossless_and_pinned(self, tmp_path):
        record = self._write(tmp_path)
        table, loaded = sw.load_space_weather_cache(tmp_path / "cache-1")
        assert loaded.csv_sha256 == record.csv_sha256
        assert table.rows == _small_table().rows
        assert loaded.provenance()["retrieved_utc"] == "2026-01-01T00:00:00Z"
        assert json.loads(json.dumps(loaded.provenance(), allow_nan=False))["table_version"] \
            == "test-table-1.0"

    def test_tampered_csv_digest_fails_closed(self, tmp_path):
        self._write(tmp_path)
        csv_path = tmp_path / "cache-1" / sw.CACHE_CSV_NAME
        csv_path.write_bytes(csv_path.read_bytes().replace(b"100.0", b"101.0", 1))
        with pytest.raises(sw.SpaceWeatherCacheError, match="SHA-256"):
            sw.load_space_weather_cache(tmp_path / "cache-1")

    def test_manifest_row_count_mismatch_fails_closed(self, tmp_path):
        self._write(tmp_path)
        manifest_path = tmp_path / "cache-1" / sw.CACHE_MANIFEST_NAME
        doc = json.loads(manifest_path.read_text())
        doc["file"]["rows"] = 3
        manifest_path.write_text(json.dumps(doc))
        with pytest.raises(sw.SpaceWeatherCacheError, match="rows"):
            sw.load_space_weather_cache(tmp_path / "cache-1")

    def test_bundled_cache_loads_and_covers_the_storms(self):
        table, record = sw.load_space_weather_cache(sw.BUNDLED_CACHE_DIR)
        assert table.version == sw.BUNDLED_TABLE_VERSION
        assert record.row_count == len(table.rows) == 1096
        assert re_hex64(record.csv_sha256) and re_hex64(record.source_sha256)
        days = {row.day for row in table.rows}
        for storm_day in (date(1989, 3, 13), date(2003, 10, 29), date(2024, 5, 10)):
            assert storm_day in days

    def test_bundled_fetch_is_reproducible_from_source_digest(self):
        _, record = sw.load_space_weather_cache(sw.BUNDLED_CACHE_DIR)
        assert record.source_url.startswith("https://kp.gfz-potsdam.de/")
        assert "CC BY" in record.source_license
        assert record.row_epoch == sw.ROW_EPOCH

    def test_bundled_cache_ships_in_the_wheel(self):
        """setuptools packages only .py files unless pyproject's package-data
        names the rest; a wheel install without these two files cannot load
        the bundled cache at all."""
        tomllib = pytest.importorskip("tomllib") if sys.version_info >= (3, 11) \
            else pytest.importorskip("tomli")
        package_root = sw.BUNDLED_CACHE_DIR.parents[2]
        pyproject = package_root.parents[1] / "pyproject.toml"
        if not pyproject.is_file():
            pytest.skip("installed package: no pyproject.toml beside it")
        globs = tomllib.loads(pyproject.read_text(encoding="utf-8"))[
            "tool"]["setuptools"]["package-data"]["orbitopt"]
        for name in (sw.CACHE_CSV_NAME, sw.CACHE_MANIFEST_NAME):
            relative = (sw.BUNDLED_CACHE_DIR / name).relative_to(package_root)
            assert any(fnmatch.fnmatch(relative.as_posix(), g) for g in globs), relative

    def test_row_epoch_is_ut_day_centre(self):
        assert sw.row_epoch_mjd2000(date(2000, 1, 1)) == 0.5
        assert sw.row_epoch_mjd2000(date(1989, 3, 13)) == pytest.approx(ONSET_1989)


def re_hex64(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class TestHistoricalProvider:
    def test_linear_interpolation_midpoint(self):
        table = _small_table()
        provider = sw.HistoricalSpaceWeather(table, interpolation="linear",
                                             out_of_range="clamp")
        t_mid = table.t_start_mjd2000 + 0.5
        sample = provider.sample(t_mid)
        assert sample.status == "historical"
        assert sample.values["f107_sfui"] == pytest.approx(150.0)
        assert sample.values["ap_index"] == pytest.approx(20.0)
        assert sample.values["dst_nt"] is None

    def test_step_rule_holds_previous_row(self):
        table = _small_table()
        provider = sw.HistoricalSpaceWeather(table, interpolation="step",
                                             out_of_range="clamp")
        sample = provider.sample(table.t_start_mjd2000 + 0.5)
        assert sample.values["f107_sfui"] == pytest.approx(100.0)

    def test_query_outside_table_span_fails_closed(self):
        provider = sw.HistoricalSpaceWeather(_small_table())
        with pytest.raises(sw.SpaceWeatherOutOfRange, match="fail_closed"):
            provider.sample(-100.0)
        with pytest.raises(sw.SpaceWeatherOutOfRange):
            provider.sample(_small_table().t_end_mjd2000 + 3.0)

    def test_clamp_policy_records_extrapolation_on_the_sample(self):
        provider = sw.HistoricalSpaceWeather(_small_table(), out_of_range="clamp")
        before = provider.sample(_small_table().t_start_mjd2000 - 3.0)
        assert before.values["f107_sfui"] == pytest.approx(100.0)
        assert before.extrapolation == "clamped_low"
        after = provider.sample(_small_table().t_start_mjd2000 + 5.0)
        assert after.extrapolation == "clamped_high"
        inside = provider.sample(_small_table().t_start_mjd2000)
        assert inside.extrapolation == "none"

    def test_column_span_out_of_range_honours_policy(self):
        rows = (sw.DailyIndexRow(day=date(2024, 1, 1), ap_index=10.0),
                sw.DailyIndexRow(day=date(2024, 1, 2), ap_index=20.0, f107_sfui=100.0),
                sw.DailyIndexRow(day=date(2024, 1, 3), ap_index=30.0, f107_sfui=120.0))
        table = sw.DailyIndexTable(version="gap-table", rows=rows)
        strict = sw.HistoricalSpaceWeather(table)
        with pytest.raises(sw.SpaceWeatherOutOfRange, match="f107"):
            strict.sample(sw.row_epoch_mjd2000(date(2024, 1, 1)))
        clamped = sw.HistoricalSpaceWeather(table, out_of_range="clamp")
        sample = clamped.sample(sw.row_epoch_mjd2000(date(2024, 1, 1)))
        assert sample.values["f107_sfui"] == pytest.approx(100.0)
        assert sample.values["ap_index"] == pytest.approx(10.0)
        assert sample.extrapolation == "clamped_low"

    @pytest.mark.parametrize("interpolation", sw.INTERPOLATION_RULES)
    @pytest.mark.parametrize("policy", sw.OUT_OF_RANGE_POLICIES)
    def test_missing_day_inside_the_span_fails_closed(self, interpolation, policy):
        rows = (sw.DailyIndexRow(day=date(2024, 1, 1), ap_index=10.0),
                sw.DailyIndexRow(day=date(2024, 1, 2), ap_index=20.0),
                sw.DailyIndexRow(day=date(2024, 1, 4), ap_index=40.0))
        provider = sw.HistoricalSpaceWeather(sw.DailyIndexTable(version="hole", rows=rows),
                                             interpolation=interpolation, out_of_range=policy)
        day2 = sw.row_epoch_mjd2000(date(2024, 1, 2))
        assert provider.sample(day2).values["ap_index"] == pytest.approx(20.0)
        assert provider.sample(day2 - 0.5).values["ap_index"] is not None  # day 1..2 is whole
        with pytest.raises(sw.SpaceWeatherOutOfRange, match="gap"):
            provider.sample(day2 + 0.25)

    def test_bundled_years_between_storm_windows_fail_closed(self):
        provider = sw.HistoricalSpaceWeather.from_bundled(out_of_range="clamp")
        with pytest.raises(sw.SpaceWeatherOutOfRange, match="gap"):
            provider.sample(sw.row_epoch_mjd2000(date(1995, 1, 1)))
        with pytest.raises(sw.SpaceWeatherOutOfRange, match="f107a_sfui data gap"):
            provider.sample(sw.row_epoch_mjd2000(date(2024, 8, 15)))  # no complete 81-day window

    def test_bundled_storm_day_answers_official_values(self):
        provider = sw.HistoricalSpaceWeather.from_bundled()
        sample = provider.sample(ONSET_1989)
        assert sample.status == "historical" and sample.extrapolation == "none"
        assert sample.values["ap_index"] == pytest.approx(246.0)
        assert sample.values["kp_index"] == pytest.approx(8.125)
        assert sample.values["f107_sfui"] == pytest.approx(256.0)
        assert sample.values["dst_nt"] is None  # bundled table carries no Dst

    def test_determinism_two_loads_identical(self):
        a = sw.HistoricalSpaceWeather.from_bundled().sample(ONSET_1989 + 40.0)
        b = sw.HistoricalSpaceWeather.from_bundled().sample(ONSET_1989 + 40.0)
        assert a.to_dict() == b.to_dict()

    def test_provenance_doc_is_the_strict_json_run_record(self):
        provider = sw.HistoricalSpaceWeather.from_bundled()
        doc = provider.provenance_doc()
        text = json.dumps(doc, allow_nan=False)
        assert doc["kind"] == "historical"
        assert doc["table_version"] == sw.BUNDLED_TABLE_VERSION
        assert doc["interpolation_rule"] == "linear"
        assert doc["out_of_range_policy"] == "fail_closed"
        assert re_hex64(doc["cache"]["csv_sha256"])
        assert json.loads(text)["cache"]["source_sha256"] == doc["cache"]["source_sha256"]

    def test_constant_provider(self):
        provider = sw.ConstantSpaceWeather({"f107_sfui": 180.0, "ap_index": 12.0})
        sample = provider.sample(1234.5)
        assert sample.status == "constant"
        assert sample.values["f107_sfui"] == 180.0 and sample.values["kp_index"] is None
        assert provider.provenance_doc()["kind"] == "constant"
        with pytest.raises(sw.SpaceWeatherParseError):
            sw.ConstantSpaceWeather({"not_a_column": 1.0})


class TestStormPresets:
    def test_all_expected_presets_exist(self):
        assert set(sw.list_storm_presets()) == {"march-1989", "halloween-2003",
                                               "may-2024", "carrington-1859"}
        with pytest.raises(sw.SpaceWeatherCacheError, match="unknown storm preset"):
            sw.storm_preset("tooele-1909")

    def test_real_presets_agree_with_the_bundled_table_on_onset_day(self):
        historical = sw.HistoricalSpaceWeather.from_bundled()
        for preset_id in ("march-1989", "halloween-2003", "may-2024"):
            preset = sw.storm_preset(preset_id)
            measured = historical.sample(preset.onset_t_mjd2000).values
            node = preset.nodes[0].values
            assert node["ap_index"] == pytest.approx(measured["ap_index"]), preset_id
            # presets carry the published 3-decimal Kp / 1-decimal F10.7A
            # rounding of the same official values
            assert node["kp_index"] == pytest.approx(measured["kp_index"], abs=0.001), preset_id
            assert node["f107_sfui"] == pytest.approx(measured["f107_sfui"]), preset_id
            assert node["f107a_sfui"] == pytest.approx(measured["f107a_sfui"], abs=0.06), preset_id

    def test_pre_onset_baseline_or_fail_closed(self):
        quiet = sw.StormPresetSpaceWeather("march-1989", out_of_range="baseline")
        sample = quiet.sample(ONSET_1989 - 100.0)
        assert sample.status == "storm_preset"
        assert sample.values["ap_index"] == pytest.approx(23.0)
        strict = sw.StormPresetSpaceWeather("march-1989", out_of_range="fail_closed")
        with pytest.raises(sw.SpaceWeatherOutOfRange, match="onset"):
            strict.sample(ONSET_1989 - 100.0)

    def test_onset_day_is_the_measured_storm_peak_and_interpolation_follows(self):
        provider = sw.StormPresetSpaceWeather("march-1989")
        onset = sw.storm_preset("march-1989").onset_t_mjd2000
        day0 = provider.sample(onset).values
        assert day0["ap_index"] == pytest.approx(246.0)
        assert day0["kp_index"] == pytest.approx(8.125)
        assert day0["dst_nt"] == pytest.approx(-250.0)
        halfway = provider.sample(onset + 1.5).values  # between day 1 and day 2 nodes
        assert halfway["ap_index"] == pytest.approx((158.0 + 49.0) / 2.0)
        tail = provider.sample(onset + 1000.0).values  # after the timeline: hold
        assert tail["ap_index"] == pytest.approx(26.0)

    def test_halloween_2003_dst_minima_are_the_kyoto_final_values(self):
        """Kyoto WDC final hourly Dst: -353 nT on 2003-10-29, -383 nT on
        2003-10-30 (the Halloween main phase) and -422 nT on 2003-11-20, the
        deepest of solar cycle 23. The bundled GFZ table carries no Dst, so
        these are transcribed from the WDC. Bastille Day is the July 2000
        storm, not part of this sequence."""
        preset = sw.storm_preset("halloween-2003")
        assert "Bastille" not in preset.title
        provider = sw.StormPresetSpaceWeather(preset)

        def dst_on(day):
            return provider.sample(sw.row_epoch_mjd2000(day)).values["dst_nt"]

        assert dst_on(date(2003, 10, 29)) == pytest.approx(-353.0)
        assert dst_on(date(2003, 10, 30)) == pytest.approx(-383.0)
        assert dst_on(date(2003, 11, 20)) == pytest.approx(-422.0)

    def test_carrington_is_marked_illustrative(self):
        preset = sw.storm_preset("carrington-1859")
        prov = sw.StormPresetSpaceWeather(preset)
        items = prov.provenance_doc()["data_sources"]["items"]
        assert all(item["provenance"] == "illustrative" for item in items)
        assert prov.sample(preset.onset_t_mjd2000).values["ap_index"] == pytest.approx(500.0)

    def test_preset_provenance_doc_is_strict_json(self):
        doc = sw.StormPresetSpaceWeather("halloween-2003").provenance_doc()
        json.dumps(doc, allow_nan=False)
        assert doc["preset_id"] == "halloween-2003"


class TestStochasticProvider:
    def test_draws_are_reproducible_and_order_independent(self):
        base = sw.HistoricalSpaceWeather.from_bundled()
        times = [ONSET_1989 + 1.0, sw.row_epoch_mjd2000(date(2024, 5, 11)), ONSET_1989 + 3.25]
        forward = [sw.StochasticSpaceWeather(base, seed=7).sample(t) for t in times]
        backward = [sw.StochasticSpaceWeather(base, seed=7).sample(t) for t in reversed(times)]
        assert [s.to_dict() for s in forward] == list(reversed([s.to_dict() for s in backward]))
        other = sw.StochasticSpaceWeather(base, seed=8).sample(times[0])
        assert other.values["ap_index"] != forward[0].values["ap_index"]

    def test_sample_carries_drawn_value_and_nominal_band(self):
        base = sw.ConstantSpaceWeather({"ap_index": 100.0})
        sample = sw.StochasticSpaceWeather(base, seed=42).sample(10.5)
        assert sample.status == "stochastic"
        low, central, high = sample.bands["ap_index"]
        assert central == 100.0 and low < central < high
        assert 0.0 <= sample.values["ap_index"] <= 500.0
        drawn_again = sw.StochasticSpaceWeather(base, seed=42).sample(10.5 + 1e-9)
        assert drawn_again.values["ap_index"] == sample.values["ap_index"]  # per UTC day

    def test_provenance_doc_nests_the_base_record(self):
        doc = sw.StochasticSpaceWeather(sw.HistoricalSpaceWeather.from_bundled(),
                                        seed=1).provenance_doc()
        json.dumps(doc, allow_nan=False)
        assert doc["kind"] == "stochastic" and doc["seed"] == 1
        assert doc["base"]["table_version"] == sw.BUNDLED_TABLE_VERSION

    def test_unknown_sigma_column_refused(self):
        with pytest.raises(sw.SpaceWeatherParseError):
            sw.StochasticSpaceWeather(sw.ConstantSpaceWeather({"ap_index": 10.0}),
                                      seed=1, sigmas={"ap_index2": 0.2})


class TestSampleRecord:
    def test_to_record_is_exactly_the_e20_04_vocabulary(self):
        sample = sw.HistoricalSpaceWeather.from_bundled().sample(ONSET_1989)
        assert set(sample.to_record()) == {"f107_sfui", "f107a_sfui", "ap_index", "kp_index"}

    def test_sample_dict_roundtrip(self):
        sample = sw.StochasticSpaceWeather(sw.ConstantSpaceWeather({"f107_sfui": 150.0}),
                                           seed=3).sample(0.5)
        back = sw.SpaceWeatherSample.from_dict(sample.to_dict())
        assert back.to_dict() == sample.to_dict()

    def test_envelope_and_status_are_enforced(self):
        with pytest.raises(sw.SpaceWeatherParseError, match="envelope"):
            sw.SpaceWeatherSample(t_mjd2000=0.0, values={"kp_index": 42.0}, status="historical")
        with pytest.raises(sw.SpaceWeatherParseError, match="status"):
            sw.SpaceWeatherSample(t_mjd2000=0.0, values={"kp_index": 2.0}, status="vibes")


class TestE2004Integration:
    """Runnable once the E20-04 tier (#526) is installed; skipped here."""

    def test_adapter_builds_a_space_weather_indices_record(self):
        pytest.importorskip("orbitopt.environment.spaceweather")
        sample = sw.HistoricalSpaceWeather.from_bundled().sample(ONSET_1989)
        indices = sw.to_space_weather_indices(sample)
        assert indices.f107_sfui == pytest.approx(256.0)
        assert indices.ap_index == pytest.approx(246.0)

    def test_march_1989_preset_spikes_therospheric_density_at_400_km(self):
        atmosphere = pytest.importorskip("orbitopt.environment.atmosphere")
        model = atmosphere.EmpiricalThermosphereDragModel()
        quiet = sw.to_space_weather_indices(
            sw.ConstantSpaceWeather({"f107_sfui": 150.0, "f107a_sfui": 150.0,
                                     "ap_index": 8.0, "kp_index": 2.5}).sample(0.0))
        preset = sw.StormPresetSpaceWeather("march-1989")
        storm = sw.to_space_weather_indices(preset.sample(preset.preset.onset_t_mjd2000))
        rho_quiet = model.density_kg_m3(400e3, quiet)
        rho_storm = model.density_kg_m3(400e3, storm)
        assert rho_storm > 2.0 * rho_quiet  # the AC2 spike, storm day vs mean activity
