"""E16C-07 distribution-shift calibration: the committed campaign is strict, schema-clean and gated.

These tests guard the acceptance criteria: the harness emits strict JSON that
satisfies its packaged schema, the frozen protocol digest is self-consistent,
every in-regime gate in the committed campaign holds (no miscalibrated
certificates, epsilon respected, predicted risk covers ground truth), the
risk-parameter monotonicity blocks all pass, one recorded row regenerates
bit-for-bit, and a small live run of the harness reproduces the gates.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.optimization.problem import schema_errors  # noqa: E402
from orbitopt.science.artifact import dumps_strict, loads_strict, validate_artifact  # noqa: E402

CAMPAIGN = REPO / "benchmarks" / "results" / "e16c-07" / "e16c_07_calibration.json"
SCHEMA_NAME = "e16c-07-calibration-1.0.json"


def _load_bench():
    path = REPO / "benchmarks" / "bench_e16c_07_distribution_shift.py"
    spec = importlib.util.spec_from_file_location("bench_e16c_07", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "benchmarks"))
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def document() -> dict:
    assert CAMPAIGN.is_file(), f"run benchmarks/bench_e16c_07_distribution_shift.py first: {CAMPAIGN}"
    return loads_strict(CAMPAIGN.read_text(encoding="utf-8"))


def test_campaign_passes_its_schema(document):
    assert document["format"] == "orbitopt-e16c-07-calibration-1.0"
    assert not [(e.path, e.message) for e in schema_errors(document, SCHEMA_NAME)]
    validate_artifact(document, SCHEMA_NAME)
    assert loads_strict(dumps_strict(document)) == document


def test_protocol_digest_is_self_consistent(document):
    protocol = dict(document["protocol"])
    recorded = protocol.pop("digest")
    recomputed = "sha256:" + hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    assert recomputed == recorded


def test_gates_pass_in_the_committed_campaign(document):
    verdict = document["verdict"]
    assert verdict["status"] == "pass"
    assert verdict["miscalibrated_certificates"] == 0
    assert verdict["calibration_failures"] == 0
    assert verdict["epsilon_violations"] == 0
    assert verdict["monotonicity_failures"] == 0


def test_every_arm_shift_and_regime_is_covered(document):
    arms = {row["arm"] for row in document["rows"]}
    shifts = {row["shift"] for row in document["rows"]}
    assert arms == {"cvar", "chance", "robust", "dro"}
    assert shifts == {"mean", "variance", "tail", "correlation"}
    for row in document["rows"]:
        assert set(row["ground_truth"]) == {"nominal", "shifted"}


def test_in_regime_certificates_hold_row_by_row(document):
    for row in document["rows"]:
        flags, arm = row["flags"], row["arm"]
        if arm == "chance":
            assert flags["certificate_holds"], row
            assert flags["epsilon_respected"], row
            gt = row["ground_truth"][row["train_regime"]]["violations"]["supply"]
            assert gt["cp_lower"] <= row["prediction"]["certified_upper"] + 1e-9
        elif arm == "cvar":
            assert flags["cvar_calibrated"], row
        else:
            assert flags["coverage"], row


def test_monotonicity_blocks_all_pass_and_are_shaped(document):
    blocks = document["monotonicity"]
    assert blocks
    for block in blocks:
        assert len(block["levels"]) >= 2
        assert block["monotone"], (block["cell"], block["shift"], block["train_regime"], block["diffs"])
        assert block["max_violation"] <= 0.0


def test_a_recorded_row_regenerates_identically(document):
    bench = _load_bench()
    built = bench._build_cells(bench.PROTOCOL)
    cells = {c.cell_id: c for c in built}
    bench.CELLS_INDEX.clear()
    bench.CELLS_INDEX.update({c.cell_id: i for i, c in enumerate(built)})
    row = next(r for r in document["rows"] if r["cell"] == "reserve" and r["shift"] == "correlation"
               and r["train_regime"] == "shifted" and r["param"]["value"] == 0.1)
    fresh = bench._run_row(cells["reserve"], row["shift"], row["train_regime"], row["param"]["value"],
                          bench.PROTOCOL)
    assert fresh["x"] == pytest.approx(row["x"], abs=1e-9)
    assert fresh["prediction"]["certified_upper"] == pytest.approx(row["prediction"]["certified_upper"],
                                                                   abs=1e-9)
    for regime in ("nominal", "shifted"):
        assert fresh["ground_truth"][regime]["violation"] == row["ground_truth"][regime]["violation"]
        assert fresh["ground_truth"][regime]["evaluation_failures"] == 0


def test_a_small_live_run_reproduces_the_gates(tmp_path):
    bench = _load_bench()
    quick = bench._quick(bench.PROTOCOL)
    quick["grids"] = {"cvar_alpha": [0.8, 0.95], "chance_epsilon": [0.1, 0.05], "dro_radius": [0.1, 0.25]}
    quick["ground_truth"]["n_samples"] = 1024
    quick["solver_options"]["risk"] = {"samples": 256, "validation_samples": 512}
    out = tmp_path / "campaign.json"
    doc = bench.run(quick, out, cell_ids=("newsvendor", "reserve", "portfolio", "allocation-dro"),
                    shifts=("mean",))
    assert not [(e.path, e.message) for e in schema_errors(doc, SCHEMA_NAME)]
    assert doc["verdict"]["status"] == "pass"
    assert doc["verdict"]["rows"] == 14
    assert loads_strict(out.read_text(encoding="utf-8"))["verdict"]["status"] == "pass"
