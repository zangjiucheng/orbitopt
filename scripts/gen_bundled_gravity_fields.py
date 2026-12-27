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
    {
        "out": "GRGM660PRIM_70.gfc",
        "cache": "GRGM660PRIM.gfc",
        "url": "https://icgem.gfz.de/getmodel/gfc/"
               "50844d1a07b40af4d19592e360f93304a9b63362af1643f4fe135b4a7f517c40/GRGM660PRIM.gfc",
        "n_max": 70,
        "citation": "Lemoine et al. (2013), High-degree gravity models from GRAIL primary mission data (GRGM660PRIM), JGR Planets 118:1676-1698.",
        "license": "NASA PDS GRAIL archive product (GSFC), freely distributed; ICGEM distribution, cite as given",
        "body": "moon",
        "retrieved_utc": "2026-12-26",
    },
    {
        "out": "JGM85F01_70.gfc",
        "cache": "jgm85f01.gfc",
        "url": "https://icgem.gfz.de/getmodel/gfc/"
               "80de1efc0b1c7322207164b8749b85839384d4994e1a0cc2822617eccd7f2162/jgm85f01.gfc",
        "n_max": 70,
        "citation": "Konopliv et al. (2006), A global solution for the Mars static and seasonal gravity, Mars orientation, Phobos and Deimos masses, and Mars ephemeris (MGS85F2/JGM85F01), Icarus 182:23-50.",
        "license": "NASA PDS Mars Global Surveyor archive product (JPL), freely distributed; ICGEM distribution, cite as given",
        "body": "mars",
        "retrieved_utc": "2026-12-26",
    },
    {
        "out": "SHGJ180U_70.gfc",
        "cache": "shgj180ua01.gfc",
        "url": "https://icgem.gfz.de/getmodel/gfc/"
               "9283b24c0d7b64a37ae8d45669ffb16a63496fd090dd678ddaba64ac4c99178a/shgj180ua01.gfc",
        "n_max": 70,
        "citation": "Konopliv, Banerdt & Sjogren (1999), Venus Gravity: 180th Degree and Order Model (MGNP180U/SHGJ180U), Icarus 139:3-18.",
        "license": "NASA PDS Magellan archive product (JPL), freely distributed; ICGEM distribution, cite as given",
        "body": "venus",
        "retrieved_utc": "2026-12-26",
    },
    {
        "out": "HGM008_50.gfc",
        "cache": "ggmes_100v08_sha.tab",
        "format": "shadr",
        "modelname": "HgM008",
        "url": "https://pds-geosciences.wustl.edu/messenger/mess-h-rss_mla-5-sdp-v1/"
               "messrs_1001/data/shadr/ggmes_100v08_sha.tab",
        "n_max": 50,
        "citation": "Genova et al. (2019), Geodetic evidence that Mercury has a solid inner core (HgM008 / GGMES_100V08), Geophysical Research Letters 46:3625-3633.",
        "license": "NASA PDS Geosciences Node MESSENGER archive product (GSFC), freely distributed; cite as given",
        "body": "mercury",
        "retrieved_utc": "2026-12-26",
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


def _convert_shadr(src: Path, spec: dict) -> tuple[bytes, dict]:
    """Convert a NASA PDS SHADR CSV coefficient table (km, km^3/s^2) into an
    ICGEM fully_normalized ``.gfc`` file (m, m^3/s^2) truncated to ``n_max``."""
    lines = [ln.strip() for ln in src.read_text(encoding="ascii").splitlines() if ln.strip()]
    hdr = [tok.strip() for tok in lines[0].split(",")]
    radius_m = float(hdr[0]) * 1000.0
    gm_m3_s2 = float(hdr[1]) * 1.0e9
    src_max = int(hdr[3])
    norm_flag = int(hdr[5])
    if norm_flag != 1:
        raise ValueError(f"{src}: expected fully normalized SHADR (flag=1), got {norm_flag}")
    n_max = spec["n_max"] or src_max
    out = [
        f"begin_of_head ==============================================================\n",
        f"{spec['citation']}\n",
        f"product_type                gravity_field\n",
        f"body                        {spec['body']}\n",
        f"modelname                   {spec.get('modelname', Path(spec['out']).stem)}\n",
        f"gravity_constant            {gm_m3_s2:.16e}\n",
        f"radius                      {radius_m:.10e}\n",
        f"max_degree                  {n_max}\n",
        f"max_order                   {n_max}\n",
        f"errors                      formal\n",
        f"norm                        fully_normalized\n",
        f"tide_system                 tide_free\n",
        f"truncated_max_degree        {n_max}  (orbitopt: complete to order, from {src_max})\n",
        f"key   L    M             C                         S                      sigma C                  sigma S\n",
        f"end_of_head ================================================================\n",
        f"gfc   0    0  1.0000000000000000e+00  0.0000000000000000e+00  0.0000000000000000e+00  0.0000000000000000e+00\n",
    ]
    kept = 1
    for line in lines[1:]:
        parts = [tok.strip() for tok in line.split(",")]
        if len(parts) < 4:
            continue
        degree, order = int(parts[0]), int(parts[1])
        if degree > n_max:
            continue
        c, s = float(parts[2]), float(parts[3])
        sc = float(parts[4]) if len(parts) > 4 else 0.0
        ss = float(parts[5]) if len(parts) > 5 else 0.0
        out.append(f"gfc {degree:3d} {order:4d} {c: .16e} {s: .16e} {sc: .16e} {ss: .16e}\n")
        kept += 1
    return "".join(out).encode("ascii"), {"coefficient_rows": kept, "source_max_degree": src_max}


def main(argv: list[str]) -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    only = set(argv) if argv else None
    for spec in SPECS:
        if only is not None and spec["out"] not in only:
            continue
        src = _fetch(spec)
        if spec.get("format") == "shadr":
            data, info = _convert_shadr(src, spec)
        else:
            data, info = _truncate(src, spec)
        out = DATA_DIR / spec["out"]
        out.write_bytes(data)
        sidecar = {
            "schema": "orbitopt/gravity-field-file-1.0",
            "file": spec["out"],
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
            "retrieved_utc": spec.get("retrieved_utc", datetime.date(2025, 12, 3).isoformat()),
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
