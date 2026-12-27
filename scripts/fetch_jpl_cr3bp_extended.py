"""Fetch and vendor the extended multi-system JPL CR3BP periodic-orbit catalog.

    PYTHONPATH=src python scripts/fetch_jpl_cr3bp_extended.py

Downloads 15 periodic-orbit families across four three-body systems
(Earth-Moon including the Lunar Gateway 9:2 southern NRHO, Sun-Earth L1/L2
Halo/Lyapunov/DRO, Sun-Mars L1/L2 Halo, and Jupiter-Europa L2 Halo) from the
NASA/JPL Three-Body Periodic Orbits API v1.0, hashing every raw API response
into ``src/orbitopt/data/jpl_cr3bp_extended.json``. The frozen R02-03
reference file (``jpl_cr3bp_reference.json``) is kept untouched.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "orbitopt" / "data" / "jpl_cr3bp_extended.json"
API_BASE = "https://ssd-api.jpl.nasa.gov/periodic_orbits.api"
API_VERSION = "1.0"

SELECTIONS = (
    ("earth-moon-L2-nrho-S", {"sys": "earth-moon", "family": "halo", "libr": "2", "branch": "S", "periodmax": "1.6", "periodmin": "1.4"}, 1.511, "Lunar Gateway 9:2 synodic-resonant southern NRHO"),
    ("earth-moon-L2-butterfly-N", {"sys": "earth-moon", "family": "butterfly", "branch": "N"}, 2.8, "Earth-Moon northern butterfly periodic orbit"),
    ("earth-moon-L1-vertical", {"sys": "earth-moon", "family": "vertical", "libr": "1"}, 3.6, "Earth-Moon L1 vertical periodic orbit"),
    ("earth-moon-L2-vertical", {"sys": "earth-moon", "family": "vertical", "libr": "2"}, 3.8, "Earth-Moon L2 vertical periodic orbit"),
    ("earth-moon-L1-axial", {"sys": "earth-moon", "family": "axial", "libr": "1"}, 3.4, "Earth-Moon L1 axial periodic orbit"),
    ("earth-moon-dpo", {"sys": "earth-moon", "family": "dpo"}, 1.5, "Earth-Moon distant prograde orbit"),
    ("sun-earth-L1-halo-N", {"sys": "sun-earth", "family": "halo", "libr": "1", "branch": "N"}, 3.05, "Sun-Earth L1 northern halo (SOHO/DSCOVR class)"),
    ("sun-earth-L2-halo-N", {"sys": "sun-earth", "family": "halo", "libr": "2", "branch": "N"}, 3.08, "Sun-Earth L2 northern halo (JWST/Gaia/Euclid class)"),
    ("sun-earth-L2-halo-S", {"sys": "sun-earth", "family": "halo", "libr": "2", "branch": "S"}, 3.08, "Sun-Earth L2 southern halo"),
    ("sun-earth-L1-lyapunov", {"sys": "sun-earth", "family": "lyapunov", "libr": "1"}, 3.1, "Sun-Earth L1 planar Lyapunov orbit"),
    ("sun-earth-L2-lyapunov", {"sys": "sun-earth", "family": "lyapunov", "libr": "2"}, 3.1, "Sun-Earth L2 planar Lyapunov orbit"),
    ("sun-earth-dro", {"sys": "sun-earth", "family": "dro"}, 6.0, "Sun-Earth distant retrograde orbit"),
    ("sun-mars-L1-halo-N", {"sys": "sun-mars", "family": "halo", "libr": "1", "branch": "N"}, 3.05, "Sun-Mars L1 northern halo orbit"),
    ("sun-mars-L2-halo-N", {"sys": "sun-mars", "family": "halo", "libr": "2", "branch": "N"}, 3.08, "Sun-Mars L2 northern halo orbit"),
    ("jupiter-europa-L2-halo-N", {"sys": "jupiter-europa", "family": "halo", "libr": "2", "branch": "N"}, 3.05, "Jupiter-Europa L2 northern halo orbit"),
)


def _fetch(params: dict[str, str]) -> tuple[bytes, dict]:
    url = API_BASE + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "orbitopt-cr3bp-extended-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read()
    payload = json.loads(raw)
    if payload.get("signature", {}).get("version") != API_VERSION:
        raise SystemExit(f"unexpected API signature: {payload.get('signature')!r}")
    return raw, payload


def _select(payload: dict, target_period: float) -> list[float]:
    by_name = {name: i for i, name in enumerate(payload["fields"])}
    rows = payload["data"]
    best = min(range(len(rows)),
               key=lambda i: (abs(float(rows[i][by_name["period"]]) - target_period),
                              float(rows[i][by_name["period"]]), i))
    row = rows[best]
    return [float(row[by_name[name]]) for name in
            ("x", "y", "z", "vx", "vy", "vz", "jacobi", "period", "stability")]


def main() -> int:
    entries, responses = [], []
    for entry_id, params, target_period, desc in SELECTIONS:
        raw, payload = _fetch(params)
        vals = _select(payload, target_period)
        sys_info = payload["system"]
        entries.append({
            "id": entry_id,
            "system": params["sys"],
            "system_name": sys_info["name"],
            "family": params["family"],
            "libration_point": int(params["libr"]) if "libr" in params else None,
            "branch": params.get("branch"),
            "description": desc,
            "target_period_tu": target_period,
            "state": vals[:6],
            "jacobi_c": vals[6],
            "period_tu": vals[7],
            "stability_index": vals[8],
            "mass_ratio": float(sys_info["mass_ratio"]),
            "lunit_km": float(sys_info["lunit"]),
            "tunit_s": float(sys_info["tunit"]),
        })
        responses.append({
            "entry_id": entry_id,
            "system": params["sys"],
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "count": int(payload["count"]),
        })
        print(f"  {entry_id:28s} period={vals[7]:.6f} TU C={vals[6]:.6f}")

    catalog = {
        "schema_version": "1.0",
        "source": "NASA/JPL Three-Body Periodic Orbits API",
        "source_url": API_BASE,
        "api_version": API_VERSION,
        "api_documentation": "https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html",
        "license": "Public domain (US Government work, NASA/JPL SSD)",
        "retrieved_on": datetime.date.today().isoformat(),
        "systems": sorted({e["system"] for e in entries}),
        "raw_responses": responses,
        "entries": entries,
    }
    OUT.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
