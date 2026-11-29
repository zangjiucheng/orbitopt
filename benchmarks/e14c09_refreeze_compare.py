"""E14C-09 refreeze: compare re-run shards with the committed ones, row by row.

usage: python benchmarks/e14c09_refreeze_compare.py <committed shards dir> <re-run shards dir> [--json]

A cell row is identical when success, status, stop, objective, evaluations and the verification verdict agree; a
fault row when its verdict, codes, typed reason and honest verdict agree. The other non-volatile fields are counted
too: wall clock, digests over files that hold wall clock (row_digest, artifact_digest) and provenance may differ
between two runs of the same code. Exit status 1 when any row differs on a compared field or a shard is missing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CELL_KEYS = ("success", "status", "stop", "objective", "n_evaluations", "verdict")
FAULT_KEYS = ("verdict", "codes", "reason_named", "honest_verdict")
VOLATILE = {"wall_clock_s", "llm_wall_clock_s", "replay_wall_clock_s", "verification_wall_s", "row_digest",
            "artifact_digest", "host_row_digest", "replay"}


def cell_view(row: dict) -> dict:
    return {**{k: row.get(k) for k in CELL_KEYS[:-1]}, "verdict": (row.get("verification") or {}).get("verdict")}


def rows_of(doc: dict) -> dict:
    if doc["shard"]["kind"] == "faults":
        return {(r["instance_id"], r["host"], r["fault"], r["path"]): r for r in doc["faults"]}
    return {(r["instance_id"], r["seed"]): r for r in doc["rows"]}


def compare(old_dir: Path, new_dir: Path) -> dict:
    report = {"shards": 0, "missing": [], "rows": 0, "identical": 0, "differ": [], "other_fields_differ": {}}
    for old_path in sorted(old_dir.glob("*.json")):
        new_path = new_dir / old_path.name
        if not new_path.exists():
            report["missing"].append(old_path.name)
            continue
        old, new = json.loads(old_path.read_text()), json.loads(new_path.read_text())
        report["shards"] += 1
        faults = old["shard"]["kind"] == "faults"
        old_rows, new_rows = rows_of(old), rows_of(new)
        if set(old_rows) != set(new_rows):
            report["differ"].append({"shard": old_path.stem, "keys": "row sets differ"})
        for key in sorted(old_rows, key=str):
            a, b = old_rows[key], new_rows.get(key, {})
            report["rows"] += 1
            va = {k: a.get(k) for k in FAULT_KEYS} if faults else cell_view(a)
            vb = {k: b.get(k) for k in FAULT_KEYS} if faults else cell_view(b)
            if va == vb:
                report["identical"] += 1
            else:
                report["differ"].append({"shard": old_path.stem, "row": list(key),
                                         "fields": {k: [va[k], vb.get(k)] for k in va if va[k] != vb.get(k)}})
            for k in sorted(set(a) | set(b)):
                if k not in VOLATILE and a.get(k) != b.get(k):
                    report["other_fields_differ"][k] = report["other_fields_differ"].get(k, 0) + 1
    return report


def main(argv: list[str]) -> int:
    report = compare(Path(argv[0]), Path(argv[1]))
    if "--json" in argv:
        print(json.dumps(report, indent=1))
    else:
        print(f"{report['shards']} shards, {report['rows']} rows: {report['identical']} identical, "
              f"{len(report['differ'])} differ, missing {report['missing']}")
        print(f"other non-volatile fields that differ (rows): {report['other_fields_differ']}")
        for d in report["differ"][:40]:
            print("DIFF", json.dumps(d))
    return 1 if report["differ"] or report["missing"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
