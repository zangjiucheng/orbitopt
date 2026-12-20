"""Fetch and vendor the pinned JPL CR3BP reference set for R02-03 (task #618).

Source: NASA/JPL Three-Body Periodic Orbits API, version 1.0 (2020 June),
``https://ssd-api.jpl.nasa.gov/periodic_orbits.api`` -- the Poincare Catalog
of Periodic Orbits. The API is live and unversioned beyond its ``signature``
field, so this script does not trust it silently: every query's raw response
is hashed (SHA-256) and recorded in the vendored file, the API version is
checked against 1.0, and the selection rule is deterministic -- the member
whose period is closest to a fixed target period per family/branch (ties:
smaller period, then earliest API order). Re-running this script against a
changed upstream therefore produces a different digest, which the comparison
module refuses until a human re-pins it.

One member per required family/branch (Earth-Moon): L1/L2 halo, northern
and southern; L1/L2 planar Lyapunov; and the distant retrograde orbit
family. Output: ``src/orbitopt/data/jpl_cr3bp_reference.json``. The file is
the only external input the comparison reads; tests and the benchmark run
offline against it.

    PYTHONPATH=src python scripts/fetch_jpl_cr3bp_reference.py
"""

from __future__ import annotations

import datetime
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "orbitopt" / "data" / "jpl_cr3bp_reference.json"
API_BASE = "https://ssd-api.jpl.nasa.gov/periodic_orbits.api"
API_VERSION = "1.0"
SYSTEM = "earth-moon"

#: (entry id, query parameters, target period in TU). Target periods sit
#: inside each family's range at moderate amplitude -- away from the
#: libration point, where the family is degenerate, and away from the
#: long-period tail, where one-period closure is integration-noise dominated.
SELECTIONS = (
    ("earth-moon-L1-lyapunov", {"sys": SYSTEM, "family": "lyapunov", "libr": "1"}, 3.4),
    ("earth-moon-L2-lyapunov", {"sys": SYSTEM, "family": "lyapunov", "libr": "2"}, 3.4),
    ("earth-moon-L1-halo-N", {"sys": SYSTEM, "family": "halo", "libr": "1", "branch": "N"}, 2.5),
    ("earth-moon-L1-halo-S", {"sys": SYSTEM, "family": "halo", "libr": "1", "branch": "S"}, 2.5),
    ("earth-moon-L2-halo-N", {"sys": SYSTEM, "family": "halo", "libr": "2", "branch": "N"}, 2.0),
    ("earth-moon-L2-halo-S", {"sys": SYSTEM, "family": "halo", "libr": "2", "branch": "S"}, 2.0),
    ("earth-moon-dro", {"sys": SYSTEM, "family": "dro"}, 4.0),
)


def _fetch(params: dict) -> tuple[bytes, dict]:
    url = API_BASE + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as response:
        raw = response.read()
    payload = json.loads(raw)
    if payload.get("signature", {}).get("version") != API_VERSION:
        raise SystemExit(f"unexpected API signature: {payload.get('signature')!r} "
                         f"(pinned version is {API_VERSION})")
    if not payload.get("data"):
        raise SystemExit(f"no data returned for {url}")
    return raw, payload


def _select(payload: dict, target_period: float) -> list:
    fields = payload["fields"]
    by_name = {name: i for i, name in enumerate(fields)}
    rows = payload["data"]
    best = min(range(len(rows)),
               key=lambda i: (abs(float(rows[i][by_name["period"]]) - target_period),
                              float(rows[i][by_name["period"]]), i))
    row = rows[best]
    return [float(row[by_name[name]]) for name in
            ("x", "y", "z", "vx", "vy", "vz", "jacobi", "period", "stability")]


def main() -> int:
    entries, responses, seen_system = [], [], None
    for entry_id, params, target_period in SELECTIONS:
        raw, payload = _fetch(params)
        system = payload["system"]
        fingerprint = (system["mass_ratio"], system["lunit"], system["tunit"])
        if seen_system is None:
            seen_system = fingerprint
        elif fingerprint != seen_system:
            raise SystemExit(f"{entry_id}: system fingerprint {fingerprint} differs "
                             f"from earlier queries {seen_system}")
        values = _select(payload, target_period)
        entries.append({
            "id": entry_id,
            "family": params["family"],
            "libration_point": int(params["libr"]) if "libr" in params else None,
            "branch": params.get("branch"),
            "query": dict(params),
            "target_period_tu": target_period,
            "state": values[:6],
            "jacobi_c": values[6],
            "period_tu": values[7],
            "stability_index": values[8],
            "mass_ratio": float(system["mass_ratio"]),
            "lunit_km": float(system["lunit"]),
            "tunit_s": float(system["tunit"]),
        })
        responses.append({
            "entry_id": entry_id,
            "url": API_BASE + "?" + urllib.parse.urlencode(params),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "count": int(payload["count"]),
        })
        print(f"{entry_id}: period={values[7]!r} C={values[6]!r} "
              f"sha256={responses[-1]['sha256'][:16]}...")
    catalog = {
        "schema_version": "1.0",
        "source": "NASA/JPL Three-Body Periodic Orbits API",
        "source_url": API_BASE,
        "api_version": API_VERSION,
        "api_documentation": "https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html",
        "retrieved_on": datetime.date.today().isoformat(),
        "system": SYSTEM,
        "system_name": payload["system"]["name"],
        "mass_ratio": float(system["mass_ratio"]),
        "lunit_km": float(system["lunit"]),
        "tunit_s": float(system["tunit"]),
        "raw_responses": responses,
        "entries": entries,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n")
    print(f"wrote {OUT} sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
