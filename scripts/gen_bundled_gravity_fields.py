"""Regenerate the gravity-field coefficient files shipped in
src/orbitopt/data/gravity (see orbitopt.environment.gravity.coefficients).

The data are spherical-harmonic coefficient files in ICGEM GFC format
downloaded from the ICGEM service (GFZ Potsdam) and truncated to complete
degree/order ``n_max``, so the shipped wheel carries a bounded coefficient
table; the loader truncates further at will. Each output gets a ``.json``
sidecar with the file digest, the source URL and retrieval metadata.

Run with the raw source files present in the cache directory (downloaded
lazily from the ICGEM service when missing), then commit the files::

    python scripts/gen_bundled_gravity_fields.py

Sources retrieved 2025-12-03; the sidecars record the exact bytes shipped.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "src" / "orbitopt" / "data" / "gravity"
CACHE_DIR = REPO_ROOT / ".cache" / "icgem"

END_OF_HEAD = re.compile(r"^end_of_head\b")
HEAD_PAIR = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s+(.*)$")
COEF = re.compile(r"^gfc\s+(\d+)\s+(\d+)\s+\S")

SPECS = [
    {
        "out": "EGM2008_70.gfc",
        "cache": "EGM2008_full.gfc",
        "url": "https://icgem.gfz.de/getmodel/gfc/"
               "c50128797a9cb62e936337c890e4425f03f0461d7329b09a8cc8561504465340/EGM2008.gfc",
        "n_max": 70,
        "citation": "Pavlis, Holmes, Kenyon & Factor (2008), EGM2008, EGU 2008.",
        "license": "NGA EGM2008, released by NGA for public use, distribution unlimited; the ICGEM file header states no licence terms; cite as given",
        "body": "earth",
    },
    {
        "out": "JGL100K1_70.gfc",
        "cache": "JGL100K1.gfc",
        "url": "https://icgem.gfz.de/getmodel/gfc/"
               "11a499697b582606af4c4855735ad73fa0eaeb32f8c43502022f304640a721f3/JGL100K1.gfc",
        "n_max": 70,
        "citation": "Lemoine et al., JGL100K1 lunar gravity field (1999); "
                    "ICGEM-format conversion by F. Barthelmes, GFZ (2010).",
        "license": "NASA PDS archive product (JPL), freely distributed; the ICGEM file header states no licence terms; cite as given",
        "body": "moon",
    },
    {
        "out": "JGM50C01.gfc",
        "cache": "jgm50c01.gfc",
        "url": "https://icgem.gfz.de/getmodel/gfc/"
               "3e03743db46f22e9d103b52cce8b081e46bf502d22e67ff7984437918bdaa058/jgm50c01.gfc",
        "n_max": 50,
        "citation": "Cheng, Bills & Cheng (1999), JGM50C01 Mars gravity field; "
                    "ICGEM-format conversion by F. Barthelmes, GFZ (2010).",
        "license": "NASA PDS archive product SHGMARS50C.A01 (JPL), freely distributed; the ICGEM file header states no licence terms; cite as given",
        "body": "mars",
    },
]


def _fetch(spec: dict) -> Path:
    target = CACHE_DIR / spec["cache"]
    if not target.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"fetching {spec['url']}", flush=True)
        with urllib.request.urlopen(spec["url"], timeout=600) as resp:
            target.write_bytes(resp.read())
    return target


def _truncate(src: Path, spec: dict) -> tuple[bytes, dict]:
    """Rewrite the header degree and keep coefficient rows with L <= n_max."""
    out: list[str] = []
    header_done = False
    kept = 0
    src_max = None
    with src.open("r", encoding="latin-1") as fh:
        for line in fh:
            if not header_done:
                if END_OF_HEAD.match(line):
                    header_done = True
                    if spec["n_max"] and src_max is not None and spec["n_max"] < src_max:
                        out.append(f"truncated_max_degree        {spec['n_max']}"
                                   f"  (orbitopt: complete to order, from {src_max})\n")
                elif HEAD_PAIR.match(line):
                    m = HEAD_PAIR.match(line)
                    key = m.group(1)
                    if key == "max_degree":
                        src_max = int(float(m.group(2)))
                    if key in ("max_degree", "max_order") and spec["n_max"]:
                        out.append(f"{key:<28}{spec['n_max']}\n")
                    else:
                        out.append(line)
                else:
                    out.append(line)
                continue
            m = COEF.match(line)
            if m and int(m.group(1)) <= (spec["n_max"] or 10**6):
                out.append(line)
                kept += 1
    src_max = src_max or 0
    return "".join(out).encode("ascii"), {"coefficient_rows": kept, "source_max_degree": src_max}


def main(argv: list[str]) -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        src = _fetch(spec)
        data, info = _truncate(src, spec)
        out = DATA_DIR / spec["out"]
        out.write_bytes(data)
        sidecar = {
            "schema": "orbitopt/gravity-field-file-1.0",
            "file": spec["out"],
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "retrieved_utc": datetime.date(2025, 12, 3).isoformat(),
            "source_url": spec["url"],
            "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "truncated_to_degree": spec["n_max"],
            "citation": spec["citation"],
            "license": spec["license"],
            "body": spec["body"],
            **info,
        }
        (DATA_DIR / (spec["out"] + ".json")).write_text(
            json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
        print(f"  {spec['out']}: {len(data)} B, {info['coefficient_rows']} rows, "
              f"source degree {info['source_max_degree']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
