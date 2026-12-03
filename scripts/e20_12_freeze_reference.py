#!/usr/bin/env python3
"""E20-12: freeze the SPICE truth the foundation reference adapters are qualified against.

``tests/test_e20_12_reference_adapter_qualification.py`` qualifies
:mod:`orbitopt.environment.adapters` against two kinds of reference:

* **published almanac facts** -- transcribed by hand in the test, with the
  source named there (perihelion/aphelion distances, the Moon's perigee/apogee
  bounds, the lunisolar tide ratio);
* **recorded SPICE states** -- what this script writes to
  ``tests/data/e20_12_adapter_qualification.json``.

Each record is one UTC instant and the geocentric state of the Moon and the Sun
at that instant, read straight from ``tudatpy``'s SPICE interface -- never
through ``orbitopt.environment.adapters`` -- in both frames the adapters speak
(ECLIPJ2000 and J2000), in metres, together with SPICE's own ephemeris time
(``ET``, TDB seconds past J2000) of that UTC instant. The epoch label is computed
here by a civil-calendar-to-MJD2000 conversion written against the calendar
definition, so ``epoch_mjd2000`` and ``spice_et_seconds`` form an independent
pair: the test converts the label with ``orbitopt.timescales`` and compares the
result with SPICE's number, which is the time-conversion qualification, and
compares the adapter's delivered state with the recorded state, which is the
frame/unit/centre qualification. Both are checks against something outside the
package, which is the point of the file.

The file is a regression guard too: a tudatpy/kernel upgrade that moves the
recorded states is a finding, not a silent re-baseline, so ``verify`` re-records
and reports the drift instead of writing.

Subcommands
    record --out FILE   write the reference file (needs tudatpy + SPICE kernels)
    verify [FILE]       re-record and report drift against the committed file
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

SCHEMA = "orbitopt/e20-12-reference-adapter-qualification-1.0"
DEFAULT_OUT = Path("tests/data/e20_12_adapter_qualification.json")

#: UTC instants recorded. J2000 itself, one epoch per leap-second era still in
#: force, the 29 February of a leap year, and the 2026 perihelion/aphelion
#: passages (so the almanac bands in the test can be checked at extrema).
UTC_INSTANTS = ("2000-01-01T12:00:00", "2013-09-28T12:00:00", "2024-02-29T13:00:00",
                "2026-01-03T00:00:00", "2026-07-06T00:00:00")

BODIES = (("moon", "Moon"), ("sun", "Sun"))

_SPICE_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
                 "DEC")

#: The recording key each SPICE frame name is stored under. Spelled out rather
#: than derived from the frame name: ``ECLIPJ2000`` lower-cases to a string that
#: is not the word ``ecliptic_j2000``, and the recorded key is part of the file
#: schema.
FRAME_KEYS = {"ECLIPJ2000": "ecliptic_j2000", "J2000": "j2000"}

METHOD = (
    "spice.get_body_cartesian_state_at_epoch(target, 'Earth', frame, 'NONE', et) on tudat's "
    "standard kernel pool (DE440 planetary + DE440 Moon + naif leap-second kernels), "
    "aberration 'NONE', returned metres; et from spice.convert_date_string_to_ephemeris_time "
    "of the same UTC instant. epoch_mjd2000 is derived from the UTC calendar date by the "
    "days-from-civil algorithm, independent of orbitopt.timescales. No orbitopt code is "
    "involved in any recorded number.")


def _days_from_civil(year: int, month: int, day: int) -> int:
    """Days since 1970-01-01 for a proleptic-Gregorian date (Hinnant's
    division-into-400-year-era form), checked against ``datetime`` so the
    recorded epoch labels cannot be quietly wrong."""
    y = year - (1 if month <= 2 else 0)
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (month + (-3 if month > 2 else 9)) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    if days != (dt.date(year, month, day) - dt.date(1970, 1, 1)).days:
        raise SystemExit(f"days-from-civil disagrees with datetime for {year}-{month}-{day}")
    return days


def _utc_instant_to_mjd2000(iso: str) -> float:
    """The UTC instant as MJD2000 (days since 2000-01-01 00:00:00 UTC), by
    calendar arithmetic -- not by ``orbitopt.timescales``."""
    date_part, time_part = iso.split("T")
    year, month, day = (int(p) for p in date_part.split("-"))
    hour, minute, second = (int(p) for p in time_part.split(":"))
    if (minute, second) != (0, 0) or hour not in (0, 12, 13):
        raise SystemExit(f"this script records whole/noon instants, got {iso!r}")
    day_fraction = (hour * 3600 + minute * 60 + second) / 86400.0
    return (_days_from_civil(year, month, day) - _days_from_civil(2000, 1, 1)) + day_fraction


def _spice_date_string(iso: str) -> str:
    date_part, time_part = iso.split("T")
    year, month, day = (int(p) for p in date_part.split("-"))
    return f"{year:04d}-{_SPICE_MONTHS[month - 1]}-{day:02d} {time_part.replace('-', ':')}"


def _toolchain() -> dict:
    import numpy
    import tudatpy

    return {
        "python": sys.version.split()[0],
        "tudatpy": getattr(tudatpy, "__version__", "unknown"),
        "numpy": numpy.__version__,
        "kernels": "tudatpy.interface.spice.load_standard_kernels() (DE440 + DE440 Moon + leap seconds)",
    }


def _record(instants: tuple[str, ...] = UTC_INSTANTS) -> dict:
    import numpy as np
    from tudatpy.interface import spice

    spice.load_standard_kernels()
    records = []
    for iso in instants:
        et = float(spice.convert_date_string_to_ephemeris_time(_spice_date_string(iso)))
        row = {
            "utc_iso": iso,
            "epoch_mjd2000": _utc_instant_to_mjd2000(iso),
            "spice_et_seconds": et,
            "bodies": {},
        }
        for key, naif in BODIES:
            frames = {}
            for frame in ("ECLIPJ2000", "J2000"):
                state = np.asarray(
                    spice.get_body_cartesian_state_at_epoch(naif, "Earth", frame, "NONE", et),
                    dtype=float)
                if not np.all(np.isfinite(state)):
                    raise SystemExit(f"non-finite SPICE state for {naif} at {iso}")
                frames[FRAME_KEYS[frame]] = [float(c) for c in state]
            ecl = np.asarray(frames["ecliptic_j2000"][:3])
            eq = np.asarray(frames["j2000"][:3])
            if abs(math.dist(ecl, eq) - 0.0) > 0.0 and not math.isclose(
                    float(np.linalg.norm(ecl)), float(np.linalg.norm(eq)), rel_tol=1e-9):
                raise SystemExit(f"the two frames disagree in |r| for {naif} at {iso}")
            row["bodies"][key] = {
                "geocentric_ecliptic_j2000_m": frames["ecliptic_j2000"],
                "geocentric_j2000_m": frames["j2000"],
                "distance_m": float(np.linalg.norm(ecl)),
            }
        records.append(row)
    return {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": METHOD,
        "toolchain": _toolchain(),
        "obliquity_ecliptic_j2000_arcsec_recorded_by": None,
        "note": ("Re-record with `python scripts/e20_12_freeze_reference.py record` on a host with "
                 "tudatpy. Do it when a leap second is introduced (the test compares the recorded "
                 "SPICE ephemeris time against orbitopt's transcribed leap-second table) or when "
                 "the kernel pool is upgraded."),
        "records": records,
    }


def _cmd_record(out: Path) -> int:
    doc = _record()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(doc['records'])} epochs, {len(BODIES)} bodies each)")
    return 0


def _cmd_verify(reference: Path) -> int:
    committed = json.loads(reference.read_text(encoding="utf-8"))
    if committed.get("schema") != SCHEMA:
        raise SystemExit(f"{reference}: unexpected schema {committed.get('schema')!r}")
    fresh = _record(tuple(r["utc_iso"] for r in committed["records"]))
    worst = 0.0
    for old, new in zip(committed["records"], fresh["records"]):
        if abs(old["epoch_mjd2000"] - new["epoch_mjd2000"]) > 1e-9:
            raise SystemExit(f"epoch label moved for {old['utc_iso']}")
        if abs(old["spice_et_seconds"] - new["spice_et_seconds"]) > 1e-3:
            print(f"  ET moved for {old['utc_iso']}: "
                  f"{old['spice_et_seconds']} -> {new['spice_et_seconds']}")
        for key in old["bodies"]:
            for frame in ("geocentric_ecliptic_j2000_m", "geocentric_j2000_m"):
                drift = math.dist(old["bodies"][key][frame], new["bodies"][key][frame])
                worst = max(worst, drift)
                if drift > 1.0:
                    print(f"  {old['utc_iso']} {key} {frame}: state moved {drift:.3f} m")
    print(f"drift vs committed reference: worst state movement {worst * 1e3:.3f} mm")
    return 0 if worst <= 1.0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="write the reference file")
    rec.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ver = sub.add_parser("verify", help="re-record and report drift")
    ver.add_argument("reference", nargs="?", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.cmd == "record":
        return _cmd_record(args.out)
    return _cmd_verify(args.reference)


if __name__ == "__main__":
    raise SystemExit(main())
