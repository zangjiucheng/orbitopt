"""Reproducible space-weather data integration (E20-07, epic #504).

One offline layer for the solar/geomagnetic indices mission analysis needs
-- F10.7, F10.7A, daily Ap, mean Kp, Dst -- with the reproducibility
guarantees the epic contract demands:

* **Versioned offline cache** (:func:`write_space_weather_cache` /
  :func:`load_space_weather_cache`): a canonical CSV plus a manifest that
  pins the upstream source (name, URL, license, retrieval UTC, SHA-256 of
  the *downloaded* file), the SHA-256 of the cache CSV itself, and the row
  epoch convention. Loading re-checks the digest and fails closed on
  tampering or truncation (:class:`SpaceWeatherCacheError`). The bundled
  cache -- windows of the GFZ Kp/Ap/SN/F10.7 daily table around the
  March-1989, Halloween-2003 and May-2024 storms -- ships in the package at
  ``orbitopt/data/space_weather/gfz-f107-ap-kp-daily-1.0/`` and is rebuilt
  from the official URL by ``scripts/fetch_space_weather.py --check``.
* **Parsers** for the standard tables: NOAA/SWPC CSSI ``SW-All`` CSV
  (:func:`parse_swpc_cssi_csv`), GFZ daily Kp/Ap/F10.7
  (:func:`parse_gfz_kp_daily`), Kyoto WDC Dst 1-minute
  (:func:`parse_kyoto_dst_1min`), merged by :func:`merge_daily_index_rows`
  with first-source-wins, and F10.7A derived as a centred 81-day mean of
  complete windows only (:func:`centered_rolling_f107a`).
* **Scenario providers**, all returning a common
  :class:`SpaceWeatherSample` (:meth:`SpaceWeatherSample.to_record` is
  vocabulary-compatible with the E20-04 ``spaceweather.SpaceWeatherIndices``
  record): :class:`ConstantSpaceWeather`,
  :class:`HistoricalSpaceWeather` (linear/step interpolation of the cached
  table), :class:`StormPresetSpaceWeather` (measured extreme-storm
  timelines, literature Dst), :class:`StochasticSpaceWeather` (seeded,
  order-independent multiplicative uncertainty bands on any base provider).
* **Fail-closed out-of-range policy**: queries outside a table's (or a
  column's) span raise :class:`SpaceWeatherOutOfRange` unless the provider
  was constructed with ``out_of_range="clamp"``, in which case the sample
  records ``extrapolation="clamped_low"/"clamped_high"/"clamped_both"``
  explicitly. ``provenance_doc()`` on every provider is the strict-JSON
  record every run must log: table version, digests, interpolation rule,
  out-of-range policy.

Stdlib only, like the rest of the contract layer. MJD2000 is the package
label (days since 2000-01-01 00:00 UTC, :mod:`orbitopt.timescales`); each
daily row is stamped ``ut-day-centre-1200`` -- the UT day centre, so
``t_mjd2000 = (date - 2000-01-01).days + 0.5``.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import random
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from importlib import resources
from pathlib import Path
from typing import Mapping, Protocol, Sequence, runtime_checkable

from .errors import SpaceEnvironmentError
from orbitopt.data_provenance import DataSource, data_sources_report

#: The five index columns of the canonical cache, in file order. Missing
#: values are ``None``; a whole column may be absent (e.g. Dst in the GFZ
#: table) and providers then return ``None`` for it rather than failing.
CANONICAL_COLUMNS = ("f107_sfui", "f107a_sfui", "ap_index", "kp_index", "dst_nt")

#: Physically-plausible envelopes per column; parsed or interpolated values
#: outside them mean a corrupt table, and fail closed. The daily-flux bound
#: is the *table* envelope, deliberately wider than the [30, 400] thermo-
#: sphere envelope E20-04's record enforces: the raw daily F10.7 column of
#: the official tables carries genuine flare-contaminated radio-burst spikes
#: (up to ~939 sfu, e.g. 2011-03-07) that a faithful cache preserves and the
#: consumer rejects at the record boundary.
COLUMN_BOUNDS = {
    "f107_sfui": (30.0, 1000.0),
    "f107a_sfui": (30.0, 400.0),
    "ap_index": (0.0, 500.0),
    "kp_index": (0.0, 10.0),
    "dst_nt": (-1000.0, 100.0),
}

INTERPOLATION_RULES = ("linear", "step")
OUT_OF_RANGE_POLICIES = ("fail_closed", "clamp")
EXTRAPOLATION_STATUSES = ("none", "clamped_low", "clamped_high", "clamped_both")

#: Row epoch convention of every cache this module writes and accepts.
ROW_EPOCH = "ut-day-centre-1200"

CACHE_SCHEMA = "space-weather-cache-1.0"
CACHE_CSV_NAME = "daily-indices.csv"
CACHE_MANIFEST_NAME = "manifest.json"

#: The table bundled with the package (see module docstring).
BUNDLED_TABLE_VERSION = "gfz-f107-ap-kp-daily-1.0"
BUNDLED_CACHE_DIR = Path(str(resources.files("orbitopt").joinpath("data", "space_weather", BUNDLED_TABLE_VERSION)))

#: Extended multi-cycle GFZ daily cache covering the historical storms plus
#: continuous 2015-2026 observations through Solar Cycle 25 maximum.
EXTENDED_TABLE_VERSION = "gfz-f107-ap-kp-daily-2.0"
EXTENDED_CACHE_DIR = Path(str(resources.files("orbitopt").joinpath("data", "space_weather", EXTENDED_TABLE_VERSION)))

#: NOAA SWPC monthly predicted Solar Cycle 25/26 F10.7 and sunspot forecast.
FORECAST_VERSION = "noaa-swpc-predicted-1.0"
FORECAST_CACHE_DIR = Path(str(resources.files("orbitopt").joinpath("data", "space_weather", FORECAST_VERSION)))

#: Default relative 1-sigma bands of :class:`StochasticSpaceWeather`, per
#: column: quiet-day F10.7 reproduces to a few per cent, daily Ap is wildly
#: skewed, Dst scales with storm strength -- these are scenario spreads, not
#: instrument errors.
DEFAULT_SIGMA_REL = {"f107_sfui": 0.10, "f107a_sfui": 0.05, "ap_index": 0.35,
                     "kp_index": 0.25, "dst_nt": 0.35}

_MJD2000_ZERO = date(2000, 1, 1)

#: Rows sit on whole-day centres, so adjacent days are exactly 1.0 apart;
#: the slack only absorbs float noise in that difference.
_DAY_SPACING_SLACK = 1e-9


class SpaceWeatherParseError(SpaceEnvironmentError):
    """A space-weather table is malformed: bad header, ragged fields, a value
    outside its envelope, or a date that is not a calendar date."""


class SpaceWeatherCacheError(SpaceEnvironmentError):
    """The offline cache cannot be trusted: manifest schema/fields missing,
    CSV digest mismatch (tampered or truncated), or an unknown table version /
    storm preset requested."""


class SpaceWeatherOutOfRange(SpaceEnvironmentError):
    """An epoch query lies outside the cached (or preset) span and the
    provider's out-of-range policy is ``"fail_closed"``."""


def row_epoch_mjd2000(day: date) -> float:
    """The MJD2000 label of a daily row: UT day centre, ``date + 12:00``."""
    if not isinstance(day, date):
        raise TypeError(f"row epoch needs a datetime.date, got {type(day).__name__}")
    return float((day - _MJD2000_ZERO).days) + 0.5


def _validate_column(column: str, value: float) -> None:
    lo, hi = COLUMN_BOUNDS[column]
    if not math.isfinite(value) or not lo <= value <= hi:
        raise SpaceWeatherParseError(
            f"{column} value {value!r} outside the plausible envelope [{lo}, {hi}] -- "
            "corrupt space-weather data, failing closed")


@dataclass(frozen=True)
class DailyIndexRow:
    """One station-day of indices at ``ut-day-centre-1200``. Any column may
    be ``None`` (missing); every present value is envelope-checked on
    construction, so a table built by a parser is already trustworthy."""

    day: date
    f107_sfui: float | None = None
    f107a_sfui: float | None = None
    ap_index: float | None = None
    kp_index: float | None = None
    dst_nt: float | None = None

    def __post_init__(self):
        if not isinstance(self.day, date) or isinstance(self.day, datetime):
            raise SpaceWeatherParseError(f"row day must be a datetime.date, got {self.day!r}")
        for column in CANONICAL_COLUMNS:
            value = getattr(self, column)
            if value is None:
                continue
            value = float(value)
            _validate_column(column, value)
            object.__setattr__(self, column, value)

    @property
    def t_mjd2000(self) -> float:
        return row_epoch_mjd2000(self.day)

    def value(self, column: str) -> float | None:
        return getattr(self, column)


@dataclass(frozen=True)
class DailyIndexTable:
    """Daily rows, strictly increasing in time -- the unit the cache stores
    and the providers interpolate. Duplicated or unsorted days are a data
    bug and refused."""

    version: str
    rows: tuple[DailyIndexRow, ...]

    def __post_init__(self):
        rows = tuple(self.rows)
        if not rows:
            raise SpaceWeatherParseError("a DailyIndexTable needs at least one row")
        if not isinstance(self.version, str) or not self.version.strip():
            raise SpaceWeatherParseError("DailyIndexTable version must be a non-blank string")
        prev = None
        for row in rows:
            if not isinstance(row, DailyIndexRow):
                raise SpaceWeatherParseError(f"table rows must be DailyIndexRow, got {type(row).__name__}")
            if prev is not None and row.day <= prev:
                raise SpaceWeatherParseError(
                    f"table {self.version}: days must strictly increase, but {prev} is followed by {row.day}")
            prev = row.day
        object.__setattr__(self, "rows", rows)

    @property
    def t_start_mjd2000(self) -> float:
        return self.rows[0].t_mjd2000

    @property
    def t_end_mjd2000(self) -> float:
        return self.rows[-1].t_mjd2000

    def points(self, column: str) -> tuple[tuple[float, float], ...]:
        """``(t_mjd2000, value)`` for every row carrying *column*, in time
        order -- the series a provider interpolates."""
        if column not in CANONICAL_COLUMNS:
            raise KeyError(f"unknown space-weather column {column!r}")
        return tuple((row.t_mjd2000, value) for row in self.rows
                     if (value := getattr(row, column)) is not None)


def _parse_date(token: str) -> date:
    token = token.strip()
    try:
        parts = token.split("-")
        if len(parts) != 3:
            raise ValueError
        return date(int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        raise SpaceWeatherParseError(f"not an ISO calendar date: {token!r}") from None


def _sentinel_or_none(token: str) -> float | None:
    """Blank or negative-sentinel (the ``-1`` convention of NOAA tables) means
    missing; anything else must parse as a float."""
    token = token.strip()
    if not token or token == "-1":
        return None
    try:
        value = float(token)
    except ValueError:
        raise SpaceWeatherParseError(f"not a number: {token!r}") from None
    return None if value < 0.0 else value


def _signed_or_none(token: str) -> float | None:
    """Dst is negative in every storm, so no negative value can be a
    missing-data sentinel: only a blank cell is missing."""
    token = token.strip()
    if not token:
        return None
    try:
        return float(token)
    except ValueError:
        raise SpaceWeatherParseError(f"not a number: {token!r}") from None


def parse_gfz_kp_daily(text: str, *, version: str = "gfz-kp-daily") -> DailyIndexTable:
    """Parse GFZ ``Kp_ap_Ap_SN_F107_since_1932.txt`` (whitespace-separated,
    28 fields, ``#`` comments): ``YYYY MM DD mjd mjd Bsr dB Kp1..Kp8
    ap1..ap8 Ap SN F10.7obs F10.7adj D``. ``kp_index`` is the mean of the
    eight 3-hour Kp entries (``None`` if any is the ``-1`` sentinel),
    ``ap_index`` the daily Ap, ``f107_sfui`` the daily F10.7obs; F10.7A and
    Dst are not in this file and stay ``None`` until derived
    (:func:`centered_rolling_f107a`) or merged from a Dst source."""
    rows: list[DailyIndexRow] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 28:
            raise SpaceWeatherParseError(
                f"GFZ line {lineno}: expected 28 whitespace-separated fields, got {len(fields)}")
        try:
            day = date(int(fields[0]), int(fields[1]), int(fields[2]))
        except ValueError:
            raise SpaceWeatherParseError(f"GFZ line {lineno}: bad calendar date") from None
        kps = [float(k) for k in fields[7:15]]
        kp_mean = (sum(kps) / 8.0) if all(k >= 0.0 for k in kps) else None
        ap = _sentinel_or_none(fields[23])
        f107 = _sentinel_or_none(fields[25])
        rows.append(DailyIndexRow(day=day, f107_sfui=f107, ap_index=ap, kp_index=kp_mean))
    return DailyIndexTable(version=version, rows=tuple(rows))


_SWPC_DATE_KEYS = ("swpc_date", "date")
_SWPC_YMD_KEYS = (("yr", "mo", "da"), ("y", "m", "d"))
_SWPC_F107_KEYS = ("7cm_flux(day)", "f10.7obs", "f107obs", "f10.7", "f107")
_SWPC_F107A_KEYS = ("7cm_flux_81_day_mean", "7cm_flux(81_day_mean)", "f10.7a", "f107a")
_SWPC_AP_KEYS = ("ap", "ap_daily", "observed_ap", "daily_ap")
_SWPC_AP_EST_KEYS = ("estimated_ap",)
_SWPC_KP_KEYS = ("kp", "kp_mean", "daily_kp")
_SWPC_DST_KEYS = ("dst", "dst_nt")


def _swpc_column(headers: list[str], candidates: Sequence[str]) -> int | None:
    for name in candidates:
        if name in headers:
            return headers.index(name)
    return None


def parse_swpc_cssi_csv(text: str, *, version: str = "swpc-cssi") -> DailyIndexTable:
    """Parse a NOAA/SWPC CSSI ``SW-All`` style CSV. The header (not column
    position) selects fields, tolerating the historical name changes: date
    from ``swpc_date``/``date`` (ISO ``YYYY-MM-DD`` or ``MM/DD/YY[YY]``) or
    ``yr,mo,da``; F10.7 from ``7cm_flux(Day)``; F10.7A from the 81-day mean;
    Ap from the observed column when present, falling back to
    ``estimated_ap``; Kp/Dst when present. ``-1`` and blank mean missing,
    except for Dst, where only blank does (a negative Dst is a storm)."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise SpaceWeatherParseError("SWPC CSSI table is empty")
    headers = [h.strip().lower().replace(" ", "_") for h in lines[0].split(",")]
    date_idx = _swpc_column(headers, _SWPC_DATE_KEYS)
    ymd = None
    if date_idx is None:
        for keys in _SWPC_YMD_KEYS:
            idx = [_swpc_column(headers, (k,)) for k in keys]
            if all(i is not None for i in idx):
                ymd = idx
                break
        if ymd is None:
            raise SpaceWeatherParseError(
                f"SWPC CSSI header has no date column ({_SWPC_DATE_KEYS} or yr/mo/da): {headers}")
    f107_idx = _swpc_column(headers, _SWPC_F107_KEYS)
    f107a_idx = _swpc_column(headers, _SWPC_F107A_KEYS)
    ap_idx = _swpc_column(headers, _SWPC_AP_KEYS)
    if ap_idx is None:
        ap_idx = _swpc_column(headers, _SWPC_AP_EST_KEYS)
    kp_idx = _swpc_column(headers, _SWPC_KP_KEYS)
    dst_idx = _swpc_column(headers, _SWPC_DST_KEYS)
    if f107_idx is None and f107a_idx is None and ap_idx is None:
        raise SpaceWeatherParseError("SWPC CSSI header carries no index column at all")

    rows: list[DailyIndexRow] = []
    for lineno, line in enumerate(lines[1:], start=2):
        fields = line.split(",")
        if date_idx is not None:
            day = _swpc_date(fields[date_idx].strip(), lineno)
        else:
            try:
                day = date(int(fields[ymd[0]]), int(fields[ymd[1]]), int(fields[ymd[2]]))
            except ValueError:
                raise SpaceWeatherParseError(f"SWPC CSSI line {lineno}: bad yr/mo/da") from None
        rows.append(DailyIndexRow(
            day=day,
            f107_sfui=_sentinel_or_none(fields[f107_idx]) if f107_idx is not None else None,
            f107a_sfui=_sentinel_or_none(fields[f107a_idx]) if f107a_idx is not None else None,
            ap_index=_sentinel_or_none(fields[ap_idx]) if ap_idx is not None else None,
            kp_index=_sentinel_or_none(fields[kp_idx]) if kp_idx is not None else None,
            dst_nt=_signed_or_none(fields[dst_idx]) if dst_idx is not None else None))
    return DailyIndexTable(version=version, rows=tuple(rows))


def _swpc_date(token: str, lineno: int) -> date:
    if "-" in token:
        return _parse_date(token)
    parts = token.split("/")
    try:
        month, day, year = (int(p) for p in parts)
        if year < 100:
            year += 1900 if year > 70 else 2000
        return date(year, month, day)
    except ValueError:
        raise SpaceWeatherParseError(f"SWPC CSSI line {lineno}: bad date {token!r}") from None


def parse_kyoto_dst_1min(text: str, *, version: str = "kyoto-dst") -> DailyIndexTable:
    """Parse Kyoto WDC ``dst``/``km`` 1-minute CSV (``Y,M,D,H,Min,Dst[,err]``)
    into daily-mean Dst rows: one row per UTC day present, ``dst_nt`` the mean
    over the minutes given (other columns ``None``; merge with a flux/Ap
    source to complete the table)."""
    per_day: dict[date, list[float]] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(",")
        if len(fields) < 6:
            continue  # Kyoto files carry trailing keyword/comment lines
        try:
            day = date(int(fields[0]), int(fields[1]), int(fields[2]))
            dst = float(fields[5])
        except ValueError:
            raise SpaceWeatherParseError(f"Kyoto Dst line {lineno}: malformed row {line!r}") from None
        if not -1000.0 <= dst <= 500.0:
            raise SpaceWeatherParseError(f"Kyoto Dst line {lineno}: Dst {dst} implausible")
        per_day.setdefault(day, []).append(dst)
    rows = tuple(DailyIndexRow(day=day, dst_nt=sum(v) / len(v))
                 for day, v in sorted(per_day.items()))
    return DailyIndexTable(version=version, rows=rows)


def merge_daily_index_rows(tables: Sequence[DailyIndexTable], *,
                           version: str = "merged") -> DailyIndexTable:
    """Union of daily tables, one row per day; where two sources carry the
    same day *and* the same column, the **earlier table in ``tables``
    wins** (pass the preferred source first)."""
    if not tables:
        raise SpaceWeatherParseError("merge_daily_index_rows needs at least one table")
    by_day: dict[date, dict[str, float | None]] = {}
    for table in tables:
        if not isinstance(table, DailyIndexTable):
            raise SpaceWeatherParseError("merge_daily_index_rows takes DailyIndexTable entries")
        for row in table.rows:
            slot = by_day.setdefault(row.day, {c: None for c in CANONICAL_COLUMNS})
            for column in CANONICAL_COLUMNS:
                if slot[column] is None:
                    slot[column] = getattr(row, column)
    rows = tuple(DailyIndexRow(day=day, **by_day[day]) for day in sorted(by_day))
    return DailyIndexTable(version=version, rows=rows)


def centered_rolling_f107a(rows: Sequence[DailyIndexRow], *, window: int = 81) -> list[DailyIndexRow]:
    """Fill ``f107a_sfui`` as the centred ``window``-day mean of daily F10.7
    -- computed over the *passed* series, so callers hand in the complete
    record, not a slice. A row whose window is truncated or contains a
    missing F10.7 keeps ``None``: a partial mean is not the 81-day mean the
    thermosphere laws were fitted to (documented fail-closed, not silent)."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"F10.7A window must be a positive odd number of days, got {window}")
    half = window // 2
    fluxes = [row.f107_sfui for row in rows]
    out: list[DailyIndexRow] = []
    for i, row in enumerate(rows):
        f107a = None
        if half <= i < len(rows) - half:
            chunk = fluxes[i - half:i + half + 1]
            if all(v is not None for v in chunk):
                f107a = sum(chunk) / window
        out.append(DailyIndexRow(day=row.day, f107_sfui=row.f107_sfui, f107a_sfui=f107a,
                                 ap_index=row.ap_index, kp_index=row.kp_index,
                                 dst_nt=row.dst_nt))
    return out


CACHE_CSV_HEADER = ",".join(["date", *CANONICAL_COLUMNS])


def _fmt(value: float | None) -> str:
    """Canonical cell format: ``repr`` of the stored float (shortest exact
    round-trip, locale-free) or empty for missing."""
    return "" if value is None else repr(value)


def table_to_csv(table: DailyIndexTable) -> str:
    lines = [CACHE_CSV_HEADER]
    for row in table.rows:
        lines.append(",".join([row.day.isoformat(),
                               *(_fmt(getattr(row, c)) for c in CANONICAL_COLUMNS)]))
    return "\n".join(lines) + "\n"


def csv_to_table(csv_text: str, *, version: str) -> DailyIndexTable:
    lines = csv_text.splitlines()
    if not lines or lines[0].strip() != CACHE_CSV_HEADER:
        raise SpaceWeatherCacheError(
            f"cache CSV header must be exactly {CACHE_CSV_HEADER!r}, got {lines[0] if lines else ''!r}")
    rows: list[DailyIndexRow] = []
    for lineno, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        fields = line.split(",")
        if len(fields) != len(CANONICAL_COLUMNS) + 1:
            raise SpaceWeatherCacheError(f"cache CSV line {lineno}: expected 6 fields, got {len(fields)}")
        values: dict[str, float | None] = {}
        for column, token in zip(CANONICAL_COLUMNS, fields[1:]):
            if not token:
                values[column] = None
                continue
            try:
                values[column] = float(token)
            except ValueError:
                raise SpaceWeatherCacheError(f"cache CSV line {lineno}: bad {column} {token!r}") from None
        rows.append(DailyIndexRow(day=_parse_date(fields[0]), **values))
    return DailyIndexTable(version=version, rows=tuple(rows))


@dataclass(frozen=True)
class CacheRecord:
    """What loading a cache directory yields alongside the table: the pinned
    provenance. ``provenance()`` is the dict every run must log."""

    directory: str
    table_version: str
    csv_sha256: str
    source_name: str
    source_url: str
    source_license: str
    retrieved_utc: str
    source_sha256: str
    row_count: int
    t_start_mjd2000: float
    t_end_mjd2000: float
    row_epoch: str = ROW_EPOCH

    def provenance(self) -> dict:
        return {"kind": "space-weather-cache", "schema": CACHE_SCHEMA,
                "directory": self.directory, "table_version": self.table_version,
                "csv_sha256": self.csv_sha256, "source_name": self.source_name,
                "source_url": self.source_url, "source_license": self.source_license,
                "retrieved_utc": self.retrieved_utc, "source_sha256": self.source_sha256,
                "row_count": self.row_count, "row_epoch": self.row_epoch,
                "t_start_mjd2000": self.t_start_mjd2000, "t_end_mjd2000": self.t_end_mjd2000}


def write_space_weather_cache(directory: Path | str, table: DailyIndexTable, *,
                              source_name: str, source_url: str, source_license: str,
                              retrieved_utc: str, source_sha256: str) -> CacheRecord:
    """Write ``table`` as ``daily-indices.csv`` + ``manifest.json`` under
    *directory* (created if needed). The manifest pins the digest of the
    cache CSV **and** of the upstream file it was parsed from -- the pair
    that makes ``fetch_space_weather.py --check`` meaningful."""
    directory = Path(directory)
    if not isinstance(table, DailyIndexTable):
        raise SpaceWeatherParseError("write_space_weather_cache takes a DailyIndexTable")
    directory.mkdir(parents=True, exist_ok=True)
    csv_text = table_to_csv(table)
    csv_bytes = csv_text.encode("utf-8")
    (directory / CACHE_CSV_NAME).write_bytes(csv_bytes)
    record = CacheRecord(
        directory=str(directory), table_version=table.version,
        csv_sha256=hashlib.sha256(csv_bytes).hexdigest(),
        source_name=source_name, source_url=source_url, source_license=source_license,
        retrieved_utc=retrieved_utc, source_sha256=source_sha256, row_count=len(table.rows),
        t_start_mjd2000=table.t_start_mjd2000, t_end_mjd2000=table.t_end_mjd2000)
    manifest = {"schema": CACHE_SCHEMA, "table_version": table.version, "row_epoch": ROW_EPOCH,
                "source": {"name": source_name, "url": source_url, "license": source_license,
                           "retrieved_utc": retrieved_utc, "sha256": source_sha256},
                "file": {"name": CACHE_CSV_NAME, "sha256": record.csv_sha256,
                         "rows": len(table.rows), "t_start_mjd2000": table.t_start_mjd2000,
                         "t_end_mjd2000": table.t_end_mjd2000}}
    (directory / CACHE_MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def load_space_weather_cache(directory: Path | str) -> tuple[DailyIndexTable, CacheRecord]:
    """Load a cache directory, **fail closed** unless the CSV digest, schema,
    row epoch, row count and manifest fields all agree -- an offline cache
    you cannot verify is not an offline cache. Returns ``(table, record)``;
    log ``record.provenance()`` with every run that consumes it."""
    directory = Path(directory)
    manifest_path = directory / CACHE_MANIFEST_NAME
    csv_path = directory / CACHE_CSV_NAME
    if not manifest_path.is_file() or not csv_path.is_file():
        raise SpaceWeatherCacheError(f"{directory}: not a space-weather cache (missing manifest or csv)")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SpaceWeatherCacheError(f"{manifest_path}: malformed manifest: {exc}") from None
    if manifest.get("schema") != CACHE_SCHEMA:
        raise SpaceWeatherCacheError(
            f"{manifest_path}: schema {manifest.get('schema')!r}, expected {CACHE_SCHEMA!r}")
    if manifest.get("row_epoch") != ROW_EPOCH:
        raise SpaceWeatherCacheError(
            f"{manifest_path}: row_epoch {manifest.get('row_epoch')!r}, expected {ROW_EPOCH!r}")
    source = manifest.get("source", {})
    file_doc = manifest.get("file", {})
    if file_doc.get("name") != CACHE_CSV_NAME:
        raise SpaceWeatherCacheError(f"{manifest_path}: file.name {file_doc.get('name')!r} unexpected")
    csv_bytes = csv_path.read_bytes()
    csv_sha = hashlib.sha256(csv_bytes).hexdigest()
    if csv_sha != file_doc.get("sha256"):
        raise SpaceWeatherCacheError(
            f"{csv_path}: SHA-256 {csv_sha[:12]}... does not match the manifest -- cache tampered or truncated")
    table = csv_to_table(csv_bytes.decode("utf-8"), version=str(manifest["table_version"]))
    if len(table.rows) != file_doc.get("rows"):
        raise SpaceWeatherCacheError(
            f"{manifest_path}: manifest claims {file_doc.get('rows')} rows, CSV parses to {len(table.rows)}")
    if table.t_start_mjd2000 != file_doc.get("t_start_mjd2000") or \
            table.t_end_mjd2000 != file_doc.get("t_end_mjd2000"):
        raise SpaceWeatherCacheError(f"{manifest_path}: manifest time span does not match the CSV")
    record = CacheRecord(
        directory=str(directory), table_version=str(manifest["table_version"]), csv_sha256=csv_sha,
        source_name=str(source.get("name", "")), source_url=str(source.get("url", "")),
        source_license=str(source.get("license", "")), retrieved_utc=str(source.get("retrieved_utc", "")),
        source_sha256=str(source.get("sha256", "")), row_count=len(table.rows),
        t_start_mjd2000=table.t_start_mjd2000, t_end_mjd2000=table.t_end_mjd2000,
        row_epoch=str(manifest["row_epoch"]))
    return table, record


@dataclass(frozen=True)
class SpaceWeatherSample:
    """One provider's answer at epoch ``t_mjd2000``, with its epistemic
    status attached. ``status`` is ``"historical"`` (interpolated cached
    table), ``"constant"``, ``"storm_preset"`` or ``"stochastic"`` (drawn
    from a base sample with an uncertainty band); ``extrapolation`` records
    a clamped query under ``out_of_range="clamp"``; ``bands`` holds the
    per-column ``(low, central, high)`` 1-sigma band the stochastic provider
    drew from. ``to_record()`` is the E20-04 ``SpaceWeatherIndices``
    vocabulary (f107_sfui / f107a_sfui / ap_index / kp_index) minus Dst --
    :func:`to_space_weather_indices` is the adapter."""

    t_mjd2000: float
    values: Mapping[str, float | None]
    status: str
    extrapolation: str = "none"
    bands: Mapping[str, tuple[float, float, float]] | None = None

    def __post_init__(self):
        t = float(self.t_mjd2000)
        if not math.isfinite(t):
            raise SpaceWeatherParseError("sample t_mjd2000 must be finite")
        object.__setattr__(self, "t_mjd2000", t)
        values = dict(self.values)
        if any(k not in CANONICAL_COLUMNS for k in values):
            raise SpaceWeatherParseError(
                f"unknown columns {sorted(set(values) - set(CANONICAL_COLUMNS))} in space-weather sample")
        for column, value in values.items():
            if value is not None:
                _validate_column(column, float(value))
        object.__setattr__(self, "values", values)
        if self.status not in ("historical", "constant", "storm_preset", "stochastic"):
            raise SpaceWeatherParseError(f"unknown space-weather sample status {self.status!r}")
        if self.extrapolation not in EXTRAPOLATION_STATUSES:
            raise SpaceWeatherParseError(f"unknown extrapolation status {self.extrapolation!r}")
        if self.bands is not None:
            bands = dict(self.bands)
            for column, band in bands.items():
                low, central, high = (float(b) for b in band)
                if column not in CANONICAL_COLUMNS or not low <= central <= high:
                    raise SpaceWeatherParseError(f"malformed band {column}={band!r}")
                _validate_column(column, low)
                _validate_column(column, high)
            object.__setattr__(self, "bands", bands)

    def to_record(self) -> dict:
        """The E20-04 record dict (Dst is not part of that record)."""
        return {c: self.values.get(c) for c in ("f107_sfui", "f107a_sfui", "ap_index", "kp_index")}

    def to_dict(self) -> dict:
        return {"t_mjd2000": self.t_mjd2000, "status": self.status,
                "extrapolation": self.extrapolation,
                "values": {c: self.values.get(c) for c in CANONICAL_COLUMNS},
                "bands": None if self.bands is None
                         else {c: list(self.bands[c]) for c in sorted(self.bands)}}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "SpaceWeatherSample":
        bands = doc.get("bands")
        return cls(t_mjd2000=doc["t_mjd2000"], values=dict(doc.get("values", {})),
                   status=str(doc["status"]), extrapolation=str(doc.get("extrapolation", "none")),
                   bands=None if bands is None
                   else {c: tuple(bands[c]) for c in bands})


@runtime_checkable
class SpaceWeatherProvider(Protocol):
    """The query interface scenarios and propagators consume: ask for an
    epoch, get a :class:`SpaceWeatherSample`; log ``provenance_doc()`` with
    the run. ``out_of_range`` policies raise :class:`SpaceWeatherOutOfRange`
    fail-closed or record the clamp on the sample, never silently."""

    def sample(self, t_mjd2000: float) -> SpaceWeatherSample: ...

    def provenance_doc(self) -> dict: ...


class ConstantSpaceWeather:
    """One fixed index set for every epoch -- the quiet-day or campaign
    assumption. ``values`` keys are a subset of :data:`CANONICAL_COLUMNS`."""

    def __init__(self, values: Mapping[str, float]):
        values = dict(values)
        if any(k not in CANONICAL_COLUMNS for k in values):
            raise SpaceWeatherParseError(
                f"unknown columns {sorted(set(values) - set(CANONICAL_COLUMNS))} for ConstantSpaceWeather")
        for column, value in values.items():
            _validate_column(column, float(value))
        self._values = {c: float(v) for c, v in values.items()}

    def sample(self, t_mjd2000: float) -> SpaceWeatherSample:
        return SpaceWeatherSample(t_mjd2000=t_mjd2000,
                                  values={c: self._values.get(c) for c in CANONICAL_COLUMNS},
                                  status="constant")

    def provenance_doc(self) -> dict:
        return {"kind": "constant", "values": dict(self._values)}


class HistoricalSpaceWeather:
    """Interpolate a cached :class:`DailyIndexTable` at any epoch.
    ``interpolation`` is ``"linear"`` (between successive daily row epochs)
    or ``"step"`` (previous row holds); ``out_of_range`` is
    ``"fail_closed"`` (raise :class:`SpaceWeatherOutOfRange`) or ``"clamp"``
    (use the end value and record it in ``extrapolation``). Columns that
    are entirely absent from the table return ``None`` -- never an error.
    An epoch between two rows of a column more than one day apart (a
    missing day, or the years between the bundled storm windows) raises
    :class:`SpaceWeatherOutOfRange` under either policy: a gap is missing
    data, not an end of the table to clamp to."""

    def __init__(self, table: DailyIndexTable, record: CacheRecord | None = None, *,
                 interpolation: str = "linear", out_of_range: str = "fail_closed"):
        if not isinstance(table, DailyIndexTable):
            raise SpaceWeatherParseError("HistoricalSpaceWeather takes a DailyIndexTable")
        if interpolation not in INTERPOLATION_RULES:
            raise SpaceWeatherParseError(
                f"interpolation {interpolation!r} not in {INTERPOLATION_RULES}")
        if out_of_range not in OUT_OF_RANGE_POLICIES:
            raise SpaceWeatherParseError(f"out_of_range {out_of_range!r} not in {OUT_OF_RANGE_POLICIES}")
        self._table = table
        self._record = record
        self._interpolation = interpolation
        self._out_of_range = out_of_range
        self._points = {c: table.points(c) for c in CANONICAL_COLUMNS}

    @classmethod
    def from_cache(cls, directory: Path | str, **kwargs) -> "HistoricalSpaceWeather":
        table, record = load_space_weather_cache(directory)
        return cls(table, record, **kwargs)

    @classmethod
    def from_bundled(cls, **kwargs) -> "HistoricalSpaceWeather":
        """The GFZ storm-window table shipped with the package."""
        return cls.from_cache(BUNDLED_CACHE_DIR, **kwargs)

    def _value_at(self, column: str, t: float) -> tuple[float | None, str]:
        points = self._points[column]
        if not points:
            return None, "none"
        first, last = points[0][0], points[-1][0]
        if t <= first or t >= last:
            below, above = t < first, t > last
            if self._out_of_range == "fail_closed" and (below or above):
                raise SpaceWeatherOutOfRange(
                    f"epoch {t} outside {column} span [{first}, {last}] of table "
                    f"{self._table.version!r} (policy fail_closed)")
            value = points[0][1] if t <= first else points[-1][1]
            flag = ("clamped_both" if (below and above) else
                    "clamped_low" if below else "clamped_high" if above else "none")
            return value, flag
        idx = bisect_right([p[0] for p in points], t)
        (t0, v0), (t1, v1) = points[idx - 1], points[idx]
        if t != t0 and t1 - t0 > 1.0 + _DAY_SPACING_SLACK:
            raise SpaceWeatherOutOfRange(
                f"epoch {t} falls in a {column} data gap ({t1 - t0:g} days between rows at "
                f"{t0} and {t1}) of table {self._table.version!r}; missing days are not "
                "interpolated or held")
        if self._interpolation == "step":
            return v0, "none"
        return v0 + (v1 - v0) * (t - t0) / (t1 - t0), "none"

    def sample(self, t_mjd2000: float) -> SpaceWeatherSample:
        t = float(t_mjd2000)
        if not math.isfinite(t):
            raise ValueError("sample epoch must be finite")
        below = t < self._table.t_start_mjd2000
        above = t > self._table.t_end_mjd2000
        if (below or above) and self._out_of_range == "fail_closed":
            raise SpaceWeatherOutOfRange(
                f"epoch {t} outside table {self._table.version!r} span "
                f"[{self._table.t_start_mjd2000}, {self._table.t_end_mjd2000}] (policy fail_closed)")
        values: dict[str, float | None] = {}
        flags: list[str] = []
        for column in CANONICAL_COLUMNS:
            value, flag = self._value_at(column, t)
            values[column] = value
            if value is not None:
                flags.append(flag)
        if below or above:
            flags.append("clamped_both" if (below and above) else
                         "clamped_low" if below else "clamped_high")
        if "clamped_both" in flags or ("clamped_low" in flags and "clamped_high" in flags):
            combined = "clamped_both"
        elif "clamped_low" in flags:
            combined = "clamped_low"
        elif "clamped_high" in flags:
            combined = "clamped_high"
        else:
            combined = "none"
        return SpaceWeatherSample(t_mjd2000=t, values=values, status="historical",
                                  extrapolation=combined)

    def provenance_doc(self) -> dict:
        doc = {"kind": "historical", "table_version": self._table.version,
               "interpolation_rule": self._interpolation, "out_of_range_policy": self._out_of_range,
               "row_epoch": ROW_EPOCH, "rows": len(self._table.rows),
               "t_start_mjd2000": self._table.t_start_mjd2000,
               "t_end_mjd2000": self._table.t_end_mjd2000}
        if self._record is not None:
            doc["cache"] = self._record.provenance()
        return doc


@dataclass(frozen=True)
class StormTimelineNode:
    """One measured/reconstructed day of a storm preset, ``offset_days``
    after onset; values are envelope-checked on construction."""

    offset_days: int
    values: Mapping[str, float]

    def __post_init__(self):
        values = {c: float(v) for c, v in dict(self.values).items()}
        if not values or any(c not in CANONICAL_COLUMNS for c in values):
            raise SpaceWeatherParseError(
                f"storm node values must be a non-empty subset of {CANONICAL_COLUMNS}")
        for column, value in values.items():
            _validate_column(column, value)
        if int(self.offset_days) < 0:
            raise SpaceWeatherParseError("storm node offsets are onset-relative and non-negative")
        object.__setattr__(self, "offset_days", int(self.offset_days))
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class StormPreset:
    """An extreme-geomagnetic-storm scenario: a quiet-day ``baseline``
    before onset, then a measured daily ``timeline`` (day 0 = onset day
    centre). Preset indices are literature/GFZ values -- flux/Ap/Kp from the
    official daily tables, Dst from published storm minima (the bundled
    cache carries no Dst) -- tagged per :class:`DataSource`. After the last
    node the timeline holds; epochs before onset return the baseline (or
    fail closed)."""

    preset_id: str
    title: str
    onset_t_mjd2000: float
    baseline: Mapping[str, float]
    nodes: tuple[StormTimelineNode, ...]
    reference: str
    data_sources: tuple[DataSource, ...]

    def __post_init__(self):
        for name in ("preset_id", "title", "reference"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise SpaceWeatherParseError(f"storm preset {name} is required")
        onset = float(self.onset_t_mjd2000)
        if not math.isfinite(onset):
            raise SpaceWeatherParseError("storm preset onset must be finite")
        baseline = {c: float(v) for c, v in dict(self.baseline).items()}
        if not baseline or any(c not in CANONICAL_COLUMNS for c in baseline):
            raise SpaceWeatherParseError("storm preset baseline must be a non-empty subset of columns")
        for column, value in baseline.items():
            _validate_column(column, value)
        nodes = tuple(self.nodes)
        if not nodes:
            raise SpaceWeatherParseError("storm preset needs a timeline")
        offsets = [n.offset_days for n in nodes]
        if sorted(set(offsets)) != offsets:
            raise SpaceWeatherParseError("storm timeline offsets must be sorted and unique")
        object.__setattr__(self, "onset_t_mjd2000", onset)
        object.__setattr__(self, "baseline", baseline)
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "data_sources", tuple(self.data_sources))

    @property
    def onset_day(self) -> date:
        return _MJD2000_ZERO + timedelta(days=int(self.onset_t_mjd2000 - 0.5))

    def data_source_report(self) -> dict:
        return data_sources_report(self.data_sources)


class StormPresetSpaceWeather:
    """Drive a scenario from a measured storm timeline (see
    :data:`STORM_PRESETS`). ``out_of_range="baseline"`` answers pre-onset
    epochs with the quiet-day baseline; ``"fail_closed"`` raises
    :class:`SpaceWeatherOutOfRange` instead. Between timeline nodes the
    indices interpolate linearly; after the last node they hold."""

    def __init__(self, preset: StormPreset | str, *, out_of_range: str = "baseline"):
        if isinstance(preset, str):
            preset = storm_preset(preset)
        if not isinstance(preset, StormPreset):
            raise SpaceWeatherParseError("StormPresetSpaceWeather takes a StormPreset or preset id")
        if out_of_range not in ("baseline", "fail_closed"):
            raise SpaceWeatherParseError(
                f"out_of_range {out_of_range!r} not in ('baseline', 'fail_closed')")
        self._preset = preset
        self._out_of_range = out_of_range
        self._column_points: dict[str, tuple[tuple[float, float], ...]] = {}
        for column in CANONICAL_COLUMNS:
            pts = [(preset.onset_t_mjd2000 + node.offset_days, node.values[column])
                   for node in preset.nodes if column in node.values]
            if pts:
                self._column_points[column] = tuple(pts)

    @property
    def preset(self) -> StormPreset:
        return self._preset

    def sample(self, t_mjd2000: float) -> SpaceWeatherSample:
        t = float(t_mjd2000)
        if not math.isfinite(t):
            raise ValueError("sample epoch must be finite")
        onset = self._preset.onset_t_mjd2000
        if t < onset:
            if self._out_of_range == "fail_closed":
                raise SpaceWeatherOutOfRange(
                    f"epoch {t} before storm preset {self._preset.preset_id!r} onset {onset} "
                    "(policy fail_closed)")
            return SpaceWeatherSample(t_mjd2000=t, values=dict(self._preset.baseline),
                                      status="storm_preset")
        values: dict[str, float | None] = {}
        for column in CANONICAL_COLUMNS:
            points = self._column_points.get(column)
            if not points:
                values[column] = self._preset.baseline.get(column)
                continue
            if t <= points[0][0]:
                values[column] = points[0][1]
            elif t >= points[-1][0]:
                values[column] = points[-1][1]
            else:
                ts = [p[0] for p in points]
                i = bisect_right(ts, t)
                (t0, v0), (t1, v1) = points[i - 1], points[i]
                values[column] = v0 + (v1 - v0) * (t - t0) / (t1 - t0)
        return SpaceWeatherSample(t_mjd2000=t, values=values, status="storm_preset")

    def provenance_doc(self) -> dict:
        return {"kind": "storm_preset", "preset_id": self._preset.preset_id,
                "title": self._preset.title, "onset_t_mjd2000": self._preset.onset_t_mjd2000,
                "out_of_range_policy": self._out_of_range, "reference": self._preset.reference,
                "data_sources": self._preset.data_source_report()}


def _preset_ds(item: str, provenance: str, source: str, accuracy: str = "") -> DataSource:
    return DataSource(item=item, provenance=provenance, source=source, accuracy=accuracy)


_GFZ_URL = "https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
_GFZ_CITE = ("Matzka et al. 2021, Space Weather 19, e2020SW002641, "
             "doi:10.1029/2020SW002641 (GFZ Niemegk, CC BY 4.0)")
_KYOTO_CITE = "Kyoto World Data Centre for Solar Terrestrial Science (Dst, public_estimate)"

_QUIET_DST = -12.0

STORM_PRESETS: dict[str, StormPreset] = {p.preset_id: p for p in (
    StormPreset(
        preset_id="march-1989",
        title="March 1989 Quebec storm (G497, onset 1989-03-13)",
        onset_t_mjd2000=row_epoch_mjd2000(date(1989, 3, 13)),
        baseline={"f107_sfui": 240.5, "f107a_sfui": 207.8, "ap_index": 23.0, "kp_index": 3.542,
                  "dst_nt": _QUIET_DST},
        nodes=(
            StormTimelineNode(0, {"f107_sfui": 256.0, "f107a_sfui": 207.8, "ap_index": 246.0,
                                  "kp_index": 8.125, "dst_nt": -250.0}),
            StormTimelineNode(1, {"f107_sfui": 266.7, "f107a_sfui": 207.7, "ap_index": 158.0,
                                  "kp_index": 6.917, "dst_nt": -589.0}),
            StormTimelineNode(2, {"f107_sfui": 258.5, "f107a_sfui": 207.8, "ap_index": 49.0,
                                  "kp_index": 4.792, "dst_nt": -120.0}),
            StormTimelineNode(5, {"f107_sfui": 236.3, "f107a_sfui": 207.1, "ap_index": 15.0,
                                  "kp_index": 2.458, "dst_nt": -30.0}),
            StormTimelineNode(20, {"f107_sfui": 183.6, "f107a_sfui": 197.4, "ap_index": 26.0,
                                   "kp_index": 3.833, "dst_nt": -12.0})),
        reference="GFZ daily table (_GFZ_CITE); Dst minimum -589 nT, 1989-03-14",
        data_sources=(
            _preset_ds("march-1989 f107/ap/kp", "official", _GFZ_URL),
            _preset_ds("march-1989 dst", "public_estimate", _KYOTO_CITE, "storm minimum -589 nT"))),
    StormPreset(
        preset_id="halloween-2003",
        title="Halloween 2003 storms (Oct 29-31 and Nov 20, onset 2003-10-29)",
        onset_t_mjd2000=row_epoch_mjd2000(date(2003, 10, 29)),
        baseline={"f107_sfui": 274.4, "f107a_sfui": 147.0, "ap_index": 25.0, "kp_index": 3.750,
                  "dst_nt": _QUIET_DST},
        nodes=(
            StormTimelineNode(0, {"f107_sfui": 291.7, "f107a_sfui": 146.8, "ap_index": 204.0,
                                  "kp_index": 7.292, "dst_nt": -353.0}),
            StormTimelineNode(1, {"f107_sfui": 271.4, "f107a_sfui": 146.5, "ap_index": 191.0,
                                  "kp_index": 7.000, "dst_nt": -383.0}),
            StormTimelineNode(2, {"f107_sfui": 248.9, "f107a_sfui": 146.2, "ap_index": 116.0,
                                  "kp_index": 6.292, "dst_nt": -90.0}),
            StormTimelineNode(5, {"f107_sfui": 166.9, "f107a_sfui": 144.9, "ap_index": 13.0,
                                  "kp_index": 2.750, "dst_nt": -25.0}),
            StormTimelineNode(22, {"f107_sfui": 175.2, "f107a_sfui": 145.2, "ap_index": 150.0,
                                   "kp_index": 6.292, "dst_nt": -422.0}),
            StormTimelineNode(26, {"f107_sfui": 177.3, "f107a_sfui": 146.0, "ap_index": 13.0,
                                   "kp_index": 2.708, "dst_nt": -20.0})),
        reference=("GFZ daily table (_GFZ_CITE); Dst daily minima -353/-383/-422 nT "
                   "(2003-10-29/10-30/11-20), Kyoto WDC final Dst"),
        data_sources=(
            _preset_ds("halloween-2003 f107/ap/kp", "official", _GFZ_URL),
            _preset_ds("halloween-2003 dst", "public_estimate", _KYOTO_CITE,
                       "final minima -353 nT (10-29), -383 nT (10-30), -422 nT (11-20)"))),
    StormPreset(
        preset_id="may-2024",
        title="May 2024 Gannon superstorm (G5, onset 2024-05-10)",
        onset_t_mjd2000=row_epoch_mjd2000(date(2024, 5, 10)),
        baseline={"f107_sfui": 233.2, "f107a_sfui": 175.5, "ap_index": 5.0, "kp_index": 1.292,
                  "dst_nt": -10.0},
        nodes=(
            StormTimelineNode(0, {"f107_sfui": 223.4, "f107a_sfui": 176.2, "ap_index": 105.0,
                                  "kp_index": 4.792, "dst_nt": -150.0}),
            StormTimelineNode(1, {"f107_sfui": 213.7, "f107a_sfui": 177.1, "ap_index": 271.0,
                                  "kp_index": 8.375, "dst_nt": -361.0}),
            StormTimelineNode(3, {"f107_sfui": 215.4, "f107a_sfui": 179.1, "ap_index": 27.0,
                                  "kp_index": 3.500, "dst_nt": -60.0}),
            StormTimelineNode(10, {"f107_sfui": 199.7, "f107a_sfui": 184.9, "ap_index": 6.0,
                                   "kp_index": 1.417, "dst_nt": -15.0})),
        reference="GFZ daily table (_GFZ_CITE); Dst minimum about -361 nT, 2024-05-11",
        data_sources=(
            _preset_ds("may-2024 f107/ap/kp", "official", _GFZ_URL),
            _preset_ds("may-2024 dst", "public_estimate", _KYOTO_CITE, "minimum about -361 nT"))),
    StormPreset(
        preset_id="carrington-1859",
        title="Carrington-event design storm (1859, illustrative upper bound)",
        onset_t_mjd2000=row_epoch_mjd2000(date(1859, 9, 1)),
        baseline={"f107_sfui": 150.0, "f107a_sfui": 150.0, "ap_index": 8.0, "kp_index": 2.0,
                  "dst_nt": -10.0},
        nodes=(
            StormTimelineNode(0, {"f107_sfui": 250.0, "f107a_sfui": 190.0, "ap_index": 500.0,
                                  "kp_index": 9.0, "dst_nt": -800.0}),
            StormTimelineNode(3, {"f107_sfui": 230.0, "f107a_sfui": 185.0, "ap_index": 150.0,
                                  "kp_index": 5.5, "dst_nt": -200.0}),
            StormTimelineNode(10, {"f107_sfui": 160.0, "f107a_sfui": 150.0, "ap_index": 20.0,
                                   "kp_index": 3.0, "dst_nt": -30.0})),
        reference="Design storm from the 1859 Carrington event; no daily data exist",
        data_sources=(_preset_ds("carrington-1859 all indices", "illustrative",
                                 "design values consistent with the 1-2 Sep 1859 aurora record"),)),
)}


def storm_preset(preset_id: str) -> StormPreset:
    try:
        return STORM_PRESETS[preset_id]
    except KeyError:
        raise SpaceWeatherCacheError(
            f"unknown storm preset {preset_id!r}; known: {sorted(STORM_PRESETS)}") from None


def list_storm_presets() -> tuple[str, ...]:
    return tuple(sorted(STORM_PRESETS))


class StochasticSpaceWeather:
    """Wrap any provider with seeded, order-independent uncertainty: the
    draw for ``(seed, column, utc-day)`` comes from a SHA-256-keyed RNG, so
    querying epochs in any order, or skipping some, gives identical samples
    -- a Monte-Carlo band a rerun reproduces exactly. ``sigmas`` overrides
    :data:`DEFAULT_SIGMA_REL`; the sample carries the drawn value and the
    nominal ``(low, central, high)`` 1-sigma band (drawn values fall inside
    it about 68% of the time)."""

    def __init__(self, base: SpaceWeatherProvider, *, seed: int,
                 sigmas: Mapping[str, float] | None = None):
        if not isinstance(seed, int):
            raise SpaceWeatherParseError("StochasticSpaceWeather seed must be an int")
        sigmas = dict(DEFAULT_SIGMA_REL if sigmas is None else sigmas)
        if any(c not in CANONICAL_COLUMNS for c in sigmas):
            raise SpaceWeatherParseError("unknown sigma columns")
        for sigma in sigmas.values():
            if not 0.0 < float(sigma) <= 1.0:
                raise SpaceWeatherParseError(f"sigma {sigma!r} must be in (0, 1]")
        self._base = base
        self._seed = int(seed)
        self._sigmas = {c: float(s) for c, s in sigmas.items()}

    @staticmethod
    def _rng(seed: int, column: str, day: int) -> random.Random:
        digest = hashlib.sha256(f"{seed}|{column}|{day}".encode("utf-8")).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def sample(self, t_mjd2000: float) -> SpaceWeatherSample:
        central = self._base.sample(t_mjd2000)
        day = math.floor(central.t_mjd2000)
        values: dict[str, float | None] = {}
        bands: dict[str, tuple[float, float, float]] = {}
        for column, value in central.values.items():
            if value is None:
                values[column] = None
                continue
            sigma = self._sigmas.get(column)
            if sigma is None:
                values[column] = value
                continue
            drawn = value * (1.0 + sigma * self._rng(self._seed, column, day).gauss(0.0, 1.0))
            lo, hi = COLUMN_BOUNDS[column]
            values[column] = min(hi, max(lo, drawn))
            bands[column] = (min(hi, max(lo, value * (1.0 - sigma))), value,
                             min(hi, max(lo, value * (1.0 + sigma))))
        return SpaceWeatherSample(t_mjd2000=central.t_mjd2000, values=values, status="stochastic",
                                  extrapolation=central.extrapolation, bands=bands)

    def provenance_doc(self) -> dict:
        return {"kind": "stochastic", "seed": self._seed, "sigmas": dict(self._sigmas),
                "base": self._base.provenance_doc()}


def load_extended_space_weather_cache() -> tuple[DailyIndexTable, CacheRecord]:
    """Load the extended multi-cycle GFZ daily cache (1988-1990, 2003-2004,
    and continuous 2015-2026 Solar Cycle 24/25 observations) with SHA-256 verification."""
    return load_space_weather_cache(EXTENDED_CACHE_DIR)


def load_solar_cycle_forecast(directory: Path | str | None = None) -> tuple[tuple[dict, ...], dict]:
    """Load the pinned NOAA SWPC monthly solar-cycle F10.7/SSN forecast with
    SHA-256 verification. Returns ``(monthly_rows, manifest)``."""
    base = FORECAST_CACHE_DIR if directory is None else Path(directory)
    manifest_path = base / CACHE_MANIFEST_NAME
    if not manifest_path.is_file():
        raise SpaceWeatherCacheError(f"forecast manifest missing at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data_path = base / manifest["file"]["name"]
    raw = data_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != manifest["file"]["sha256"]:
        raise SpaceWeatherCacheError(
            f"forecast SHA-256 mismatch: file {digest[:16]}... vs manifest {manifest['file']['sha256'][:16]}...")
    rows = tuple(json.loads(raw.decode("utf-8")))
    if len(rows) != int(manifest["file"]["rows"]):
        raise SpaceWeatherCacheError(
            f"forecast row count mismatch: {len(rows)} vs manifest {manifest['file']['rows']}")
    return rows, manifest


def to_space_weather_indices(sample: SpaceWeatherSample):
    """Adapt a :class:`SpaceWeatherSample` to E20-04's
    ``spaceweather.SpaceWeatherIndices`` record (the E20-04 branch/task
    owns that class; this adapter lazy-imports it so the contract layer
    here stays importable without it)."""
    try:
        module = importlib.import_module(".spaceweather", __package__)
    except ImportError:
        raise SpaceWeatherCacheError(
            "orbitopt.environment.spaceweather (the E20-04 index record) is not available in this "
            "install; to_space_weather_indices needs the E20-04 atmosphere tier") from None
    record = sample.to_record()
    if all(v is None for v in record.values()):
        raise SpaceWeatherCacheError(
            "sample carries none of the four E20-04 indices; the record must not read as a quiet sun")
    return module.SpaceWeatherIndices.from_dict(record)


__all__ = [
    "BUNDLED_CACHE_DIR", "BUNDLED_TABLE_VERSION", "CACHE_CSV_NAME", "CACHE_MANIFEST_NAME",
    "CACHE_SCHEMA", "CANONICAL_COLUMNS", "COLUMN_BOUNDS", "CacheRecord", "ConstantSpaceWeather",
    "DEFAULT_SIGMA_REL", "DailyIndexRow", "DailyIndexTable", "EXTENDED_CACHE_DIR",
    "EXTENDED_TABLE_VERSION", "EXTRAPOLATION_STATUSES", "FORECAST_CACHE_DIR", "FORECAST_VERSION",
    "HistoricalSpaceWeather", "INTERPOLATION_RULES", "OUT_OF_RANGE_POLICIES", "ROW_EPOCH",
    "STORM_PRESETS", "SpaceWeatherCacheError", "SpaceWeatherOutOfRange", "SpaceWeatherParseError",
    "SpaceWeatherProvider", "SpaceWeatherSample", "StochasticSpaceWeather", "StormPreset",
    "StormPresetSpaceWeather", "StormTimelineNode", "centered_rolling_f107a",
    "csv_to_table", "list_storm_presets", "load_extended_space_weather_cache",
    "load_solar_cycle_forecast", "load_space_weather_cache", "merge_daily_index_rows",
    "parse_gfz_kp_daily", "parse_kyoto_dst_1min", "parse_swpc_cssi_csv", "row_epoch_mjd2000",
    "storm_preset", "table_to_csv", "to_space_weather_indices", "write_space_weather_cache",
]
