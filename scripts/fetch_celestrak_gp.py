"""Fetch and vendor real active satellite GP element sets from CelesTrak.

    PYTHONPATH=src python scripts/fetch_celestrak_gp.py

Downloads NORAD General Perturbations (GP) JSON records for six benchmark
spacecraft spanning LEO drag (ISS, GRACE-FO 1), SSO J2 precession
(Sentinel-3A), low-drag ocean altimetry (Jason-3), passive laser-ranged
geodesy (LAGEOS 1), and GEO (GOES-16), writing
``src/orbitopt/data/validation/celestrak_gp_reference.json`` with SHA-256
digests of every raw API response.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "orbitopt" / "data" / "validation" / "celestrak_gp_reference.json"
API_BASE = "https://celestrak.org/NORAD/elements/gp.php"

SATELLITES = (
    ("iss", 25544, "LEO", "Crewed space station (~420 km, 51.6 deg); high atmospheric drag & space weather sensitivity"),
    ("lageos1", 8820, "MEO", "Passive laser-ranged geodetic sphere (~5,900 km, 109.8 deg); spherical-harmonic gravity benchmark"),
    ("grace_fo_1", 43476, "LEO", "Earth gravity recovery polar mission (~480 km, 89.0 deg); precision drag & gravity benchmark"),
    ("sentinel_3a", 41335, "SSO", "ESA Copernicus Earth observation (~815 km, 98.6 deg sun-synchronous); J2 frozen-orbit precession benchmark"),
    ("jason_3", 41240, "LEO", "Precision ocean altimetry (~1,336 km, 66.0 deg); low-drag POD benchmark"),
    ("goes_16", 41866, "GEO", "NOAA geostationary weather satellite (~35,786 km, ~0 deg); GEO station-keeping benchmark"),
)


def main() -> int:
    records = []
    for slug, catnr, regime, role in SATELLITES:
        url = f"{API_BASE}?CATNR={catnr}&FORMAT=JSON"
        req = urllib.request.Request(url, headers={"User-Agent": "orbitopt-celestrak-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        gp = json.loads(raw)[0]
        records.append({
            "id": slug,
            "norad_cat_id": catnr,
            "object_name": gp["OBJECT_NAME"],
            "object_id": gp["OBJECT_ID"],
            "regime": regime,
            "benchmark_role": role,
            "epoch_utc": gp["EPOCH"],
            "mean_motion_rev_day": float(gp["MEAN_MOTION"]),
            "eccentricity": float(gp["ECCENTRICITY"]),
            "inclination_deg": float(gp["INCLINATION"]),
            "ra_of_asc_node_deg": float(gp["RA_OF_ASC_NODE"]),
            "arg_of_pericenter_deg": float(gp["ARG_OF_PERICENTER"]),
            "mean_anomaly_deg": float(gp["MEAN_ANOMALY"]),
            "bstar": float(gp["BSTAR"]),
            "raw_response": {
                "url": url,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            },
        })
        print(f"  {slug:12s} {gp['OBJECT_NAME']:16s} epoch={gp['EPOCH']}")

    doc = {
        "schema_version": "1.0",
        "source": "CelesTrak NORAD General Perturbations (GP) Element Sets API (18th Space Defense Squadron / Space-Track catalog)",
        "source_url": API_BASE,
        "license": "Public catalog elements redistributed via CelesTrak; cite CelesTrak / USSPACECOM",
        "retrieved_on": datetime.date.today().isoformat(),
        "satellites": records,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(records)} satellites)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
