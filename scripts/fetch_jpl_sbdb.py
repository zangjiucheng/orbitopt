"""Fetch and vendor the NASA/JPL Small-Body Database (SBDB) real target catalog.

    PYTHONPATH=src python scripts/fetch_jpl_sbdb.py

Downloads osculating J2000 ecliptic orbital elements and physical parameters
for iconic asteroid and comet mission targets from NASA/JPL's official SBDB API
(``https://ssd-api.jpl.nasa.gov/sbdb.api``), records every raw response's
SHA-256 digest and byte count, and writes ``src/orbitopt/data/small_bodies.json``.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "src" / "orbitopt" / "data" / "small_bodies.json"
API_BASE = "https://ssd-api.jpl.nasa.gov/sbdb.api"

TARGETS = (
    ("apophis", "99942", "Near-Earth asteroid; 2029 close approach (OSIRIS-APEX target)"),
    ("bennu", "101955", "Near-Earth asteroid; OSIRIS-REx sample-return target"),
    ("psyche", "16", "Metal-rich main-belt asteroid; NASA Psyche orbiter target"),
    ("ceres", "1", "Dwarf planet in the main belt; NASA Dawn orbiter target"),
    ("vesta", "4", "Main-belt asteroid; NASA Dawn orbiter target"),
    ("ryugu", "162173", "Near-Earth asteroid; JAXA Hayabusa2 sample-return target"),
    ("didymos", "65803", "Binary near-Earth asteroid; NASA DART & ESA Hera target"),
    ("eros", "433", "Near-Earth asteroid; NASA NEAR Shoemaker target"),
    ("itokawa", "25143", "Near-Earth asteroid; JAXA Hayabusa sample-return target"),
    ("67p", "67P", "Jupiter-family comet; ESA Rosetta orbiter & Philae lander target"),
)


def _fetch(sstr: str) -> tuple[str, bytes, dict]:
    url = f"{API_BASE}?sstr={urllib.parse.quote(sstr)}&phys-par=1"
    req = urllib.request.Request(url, headers={"User-Agent": "orbitopt-sbdb-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
    return url, raw, json.loads(raw)


def main() -> int:
    bodies = []
    for slug, sstr, note in TARGETS:
        url, raw, doc = _fetch(sstr)
        obj, orb = doc["object"], doc["orbit"]
        elems = {e["name"]: float(e["value"]) for e in orb["elements"] if e.get("value") is not None}
        phys = {p["name"]: p["value"] for p in doc.get("phys_par", []) if p.get("value") is not None}

        def opt_float(key: str) -> float | None:
            try:
                return float(phys[key]) if key in phys else None
            except (ValueError, TypeError):
                return None

        bodies.append({
            "id": slug,
            "des": obj["des"],
            "fullname": obj["fullname"].strip(),
            "spkid": obj["spkid"],
            "kind": obj["kind"],
            "neo": bool(obj.get("neo", False)),
            "pha": bool(obj.get("pha", False)),
            "orbit_class": obj.get("orbit_class", {}).get("name", ""),
            "mission_context": note,
            "orbit": {
                "epoch_jd": float(orb["epoch"]),
                "equinox": orb.get("equinox", "J2000"),
                "a_au": elems["a"],
                "e": elems["e"],
                "i_deg": elems["i"],
                "om_deg": elems["om"],
                "w_deg": elems["w"],
                "ma_deg": elems["ma"],
                "q_au": elems["q"],
                "period_days": elems["per"],
                "source": orb.get("source", "JPL"),
                "solution_id": orb.get("soln_date", ""),
            },
            "physical": {
                "diameter_km": opt_float("diameter"),
                "gm_km3_s2": opt_float("GM"),
                "h_mag": opt_float("H"),
                "albedo": opt_float("albedo"),
                "rot_per_h": opt_float("rot_per"),
                "spec_B": phys.get("spec_B"),
                "spec_T": phys.get("spec_T"),
            },
            "raw_response": {
                "url": url,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "api_version": doc.get("signature", {}).get("version", ""),
            },
        })
        print(f"  {slug:10s} {obj['fullname'].strip()} sha256={bodies[-1]['raw_response']['sha256'][:16]}...")

    catalog = {
        "schema_version": "1.0",
        "source": "NASA/JPL Small-Body Database (SBDB) API",
        "source_url": API_BASE,
        "license": "Public domain (US Government work, NASA/JPL SSD)",
        "retrieved_on": datetime.date.today().isoformat(),
        "bodies": bodies,
    }
    OUT.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(bodies)} bodies)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
