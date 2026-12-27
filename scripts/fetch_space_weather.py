"""Rebuild / verify the bundled space-weather cache (E20-07, task #529).

    PYTHONPATH=src python scripts/fetch_space_weather.py            # rebuild
    PYTHONPATH=src python scripts/fetch_space_weather.py --check    # verify
    PYTHONPATH=src python scripts/fetch_space_weather.py --input Kp_ap_Ap_SN_F107_since_1932.txt

Downloads the official GFZ daily Kp/Ap/SN/F10.7 table (CC BY 4.0; Matzka
et al. 2021, Space Weather 19, e2020SW002641), computes F10.7A as the
centred 81-day mean over the *full* series, slices the storm windows below,
and writes the versioned offline cache the package ships at
``src/orbitopt/data/space_weather/gfz-f107-ap-kp-daily-1.0/``: the canonical
``daily-indices.csv`` plus a ``manifest.json`` pinning the CSV digest and the
digest of the upstream file it was parsed from.

``--check`` re-downloads, rebuilds and byte-compares the CSV against the
shipped cache -- the offline-reproducibility proof: the bundled table must
not drift silently. The upstream source digest may legitimately move (the
file grows daily); only the cached window is asserted byte-stable.

Windows (chosen so every E20-07 test can query the March-1989,
Halloween-2003 and May-2024 storms offline, with quiet-day context):

* 1988-12-01 .. 1990-06-30
* 2003-09-01 .. 2004-01-31
* 2024-01-01 .. 2024-12-31
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

from orbitopt.environment.space_weather import (BUNDLED_CACHE_DIR, BUNDLED_TABLE_VERSION,
                                               CACHE_CSV_NAME, DailyIndexTable,
                                               EXTENDED_CACHE_DIR, EXTENDED_TABLE_VERSION,
                                               FORECAST_CACHE_DIR, FORECAST_VERSION,
                                               centered_rolling_f107a, parse_gfz_kp_daily,
                                               table_to_csv, write_space_weather_cache)

SOURCE_URL = "https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt"
SOURCE_NAME = ("GFZ daily Kp/Ap/SN/F10.7 table Kp_ap_Ap_SN_F107_since_1932.txt; cite Matzka et "
               "al. 2021, Space Weather 19, e2020SW002641, doi:10.1029/2020SW002641")
SOURCE_LICENSE = "CC BY 4.0 (sunspot numbers CC BY-NC 4.0)"
NOAA_FORECAST_URL = "https://services.swpc.noaa.gov/json/solar-cycle/predicted-solar-cycle.json"

WINDOWS = ((date(1988, 12, 1), date(1990, 6, 30)),
           (date(2003, 9, 1), date(2004, 1, 31)),
           (date(2024, 1, 1), date(2024, 12, 31)))

EXTENDED_HISTORY_WINDOWS = ((date(1988, 12, 1), date(1990, 6, 30)),
                            (date(2003, 9, 1), date(2004, 1, 31)))
EXTENDED_CONTINUOUS_START = date(2015, 1, 1)


def _download() -> bytes:
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "orbitopt E20-07"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def build_table(text: str, *, extended: bool = False) -> DailyIndexTable:
    version = EXTENDED_TABLE_VERSION if extended else BUNDLED_TABLE_VERSION
    full = parse_gfz_kp_daily(text, version=version).rows
    filled = centered_rolling_f107a(full)
    if extended:
        observed_last = max(row.day for row in filled if row.f107_sfui is not None and row.ap_index is not None)
        windows = (*EXTENDED_HISTORY_WINDOWS, (EXTENDED_CONTINUOUS_START, observed_last))
    else:
        windows = WINDOWS
    rows = [row for start, end in windows for row in filled if start <= row.day <= end]
    if not rows:
        raise SystemExit("no rows fell inside the configured windows -- upstream format drift?")
    return DailyIndexTable(version=version, rows=tuple(rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=BUNDLED_CACHE_DIR.parent,
                        help="cache parent directory (default: package data dir)")
    parser.add_argument("--input", type=Path,
                        help="parse this already-downloaded GFZ file instead of fetching")
    parser.add_argument("--extended", action="store_true",
                        help="build/check the extended 2.0 multi-cycle cache (2015-latest + storms)")
    parser.add_argument("--check", action="store_true",
                        help="re-fetch, rebuild and byte-compare the shipped cache CSV")
    args = parser.parse_args(argv)

    raw = args.input.read_bytes() if args.input else _download()
    table = build_table(raw.decode("utf-8", errors="replace"), extended=args.extended)
    csv_bytes = table_to_csv(table).encode("utf-8")
    target = args.out / (EXTENDED_TABLE_VERSION if args.extended else BUNDLED_TABLE_VERSION)

    if args.check:
        shipped = (target / CACHE_CSV_NAME).read_bytes()
        if shipped == csv_bytes:
            print(f"cache CSV byte-identical to the {len(table.rows)}-row rebuild "
                  f"({target / CACHE_CSV_NAME})")
            return 0
        print(f"MISMATCH: shipped {len(shipped)} B vs rebuilt {len(csv_bytes)} B at "
              f"{target / CACHE_CSV_NAME}", file=sys.stderr)
        return 1

    record = write_space_weather_cache(
        target, table, source_name=SOURCE_NAME, source_url=SOURCE_URL,
        source_license=SOURCE_LICENSE,
        retrieved_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        source_sha256=hashlib.sha256(raw).hexdigest())
    print(f"wrote {target / CACHE_CSV_NAME}: {record.row_count} rows, "
          f"MJD2000 [{record.t_start_mjd2000}, {record.t_end_mjd2000}], "
          f"csv sha256 {record.csv_sha256[:16]}..., source sha256 {record.source_sha256[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
