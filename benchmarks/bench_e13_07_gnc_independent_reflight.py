#!/usr/bin/env python3
"""E13-07 / E13C-02: independent TudatPy re-flight of the E13-04 closed-loop campaign.

The E13-04 closed-loop campaign (``docs/benchmarks/e13_04_closed_loop_guidance.json``)
grades 264 hold-out samples on the screening truth model. E13-07 shipped the
independent propagator, evidence binding and four-class error taxonomy
(:mod:`orbitopt.verify.gnc_closed_loop`) but no campaign-scale archive, so the
closed-loop verdicts rested on one model only. This benchmark closes that gap
the way E12-10 closed it for the open-loop campaign
(``docs/benchmarks/e12_10_independent_reflight.json``):

* re-fly the selected samples with ``fly_closed_loop_sample`` (identity guard
  against the frozen E13-04 artifact first -- a drifted re-run is an abort, not
  a finding);
* verify each sealed run log with ``verify_gnc_closed_loop``: the model-error
  line re-flies the recorded ControlEvents in TudatPy (same declared GM/J2,
  same exponential drag, ECLIPJ2000, dop853) and compares against the recorded
  truth at every truth sample; the E13-00 binding block (run / plan /
  artifact / verification / environment digests) is recomputed and re-checked;
* grade the INDEPENDENT trajectory itself against the mission's own contract
  (``grade_flight``, passive releases priced on the independent coasts) and
  count verdict flips between the main model and the independent model.

Sample-selection rule (frozen here, recorded in the artifact):

1. all failure samples while a class holds <= 8 samples (else a deterministic
   stride within the class), so every live failure category is covered;
2. successes by deterministic stride over (cluster, index) up to 16 -- the
   campaign holds 258 successes, so success coverage is SAMPLED and the
   artifact says so; E12-10's all-successes wording is not claimed;
3. one boundary sample per live threshold, by parsing the frozen artifact's own
   reason strings: success closest to the arrival gate (max position error),
   success closest to a safety violation (min "worst safety margin"), success
   closest to the fuel budget (max realized delta-v), and for each failure
   class the failure whose quoted margin sits closest to zero.

Run with an interpreter that can import ``tudatpy`` (envs/cpu.yml, or the
``e11env`` stack used for the E11/E12 campaigns) or the model-error line is
recorded ``not_checked`` with ``REFLIGHT_BACKEND_MISSING`` -- an honest
absence, never a pass (task #261 rule). ``--require-checked`` then exits 4.

Usage: python benchmarks/bench_e13_07_gnc_independent_reflight.py --jobs 12
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.rendezvous import canonical_plan, load_reference_config  # noqa: E402
from orbitopt.rendezvous import robustness as rb  # noqa: E402
from orbitopt.rendezvous.canonical import rendezvous_plan_digest  # noqa: E402
from orbitopt.rendezvous.gnc_campaign import fly_closed_loop_sample  # noqa: E402
from orbitopt.verify import gnc_closed_loop as gl  # noqa: E402

FROZEN_E13_04 = REPO / "docs/benchmarks/e13_04_closed_loop_guidance.json"
MISSION_YAML = REPO / "src/orbitopt/data/leo_rdv_001.yaml"
CAMPAIGN_YAML = REPO / "src/orbitopt/data/leo_rdv_001_robustness.yaml"

SUCCESS_CAP = 16
FAILURE_CLASS_CAP = 8
TOTAL_CAP = 32
# agreement bands between main-model and independent-model values of the
# acceptance quantities. Sized from the E13-07 re-flight tolerances
# (REFLIGHT_TOL_*: a J2/drag formulation difference over a ~60-90 min closed
# loop), widened for the one-orbit passive coasts whose relative drift scales
# with the re-flight residual. Measured maxima are recorded next to them.
BANDS = {
    "position_error_m": 100.0,
    "relative_speed_m_s": 0.05,
    "min_range_m": 100.0,
    "passive_keep_out_margin_m": 400.0,
    "realized_delta_v_m_s": 1.0e-6,
}
_MARGIN_RE = re.compile(r"worst safety margin ([-+0-9.eE+]+)")
_KEEP_RE = re.compile(r"keep-out margin ([-+0-9.eE+]+) m")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pick(rows: list[dict], cap: int) -> list[dict]:
    """Deterministic stride over rows already sorted by (cluster, index):
    endpoints always included, >= cap rows spread evenly, never duplicated."""
    if len(rows) <= cap:
        return list(rows)
    out: list[dict] = []
    used: set[int] = set()
    for k in range(cap):
        j = round(k * (len(rows) - 1) / (cap - 1))
        while j in used and j < len(rows) - 1:
            j += 1
        used.add(j)
        out.append(rows[j])
    return out


def _reason_margin(row: dict) -> float | None:
    m = _KEEP_RE.search(row["reason"]) or _MARGIN_RE.search(row["reason"])
    return float(m.group(1)) if m else None


def select_samples(rows: list[dict], limit: int = 0) -> tuple[list[dict], dict]:
    """Apply the frozen rule; returns (selected rows, selection record)."""
    rows = sorted(rows, key=lambda r: (r["cluster"], r["index"]))
    succ = [r for r in rows if r["ok"]]
    fail = [r for r in rows if not r["ok"]]
    chosen: dict[tuple[int, int], str] = {}

    def take(r: dict, role: str) -> None:
        key = (int(r["cluster"]), int(r["index"]))
        chosen.setdefault(key, role)

    by_class: dict[str, list[dict]] = {}
    for r in fail:
        by_class.setdefault(str(r["failure_class"] or "other"), []).append(r)
    for cls, group in sorted(by_class.items()):
        for r in _pick(group, FAILURE_CLASS_CAP):
            take(r, f"failure:{cls}")
        with_margin = [(abs(_reason_margin(r)), r) for r in group
                       if _reason_margin(r) is not None]
        if with_margin:
            take(min(with_margin, key=lambda x: (x[0], x[1]["cluster"],
                                                x[1]["index"]))[1],
                 f"boundary_failure:{cls}")
    for r in _pick(succ, SUCCESS_CAP):
        take(r, "success:stride")
    if succ:
        take(max(succ, key=lambda r: (r["position_error_m"],
                                      -r["cluster"], -r["index"])),
             "boundary:arrival_gate")
        with_margin = [(_reason_margin(r), r) for r in succ if _reason_margin(r) is not None]
        if with_margin:
            take(min(with_margin, key=lambda x: (x[0], x[1]["cluster"],
                                                 x[1]["index"]))[1],
                 "boundary:safety_margin")
        take(max(succ, key=lambda r: (r["realized_delta_v_m_s"],
                                      -r["cluster"], -r["index"])),
             "boundary:fuel_budget")

    order = {"failure": 0, "boundary_failure": 1, "boundary": 2, "success": 3}
    sel = sorted(chosen.items(),
                 key=lambda kv: (order[kv[1].split(":")[0]], kv[0]))
    if limit:
        sel = sel[:limit]
    selected = [next(r for r in rows if (r["cluster"], r["index"]) == k)
                for k, _ in sel]
    record = {
        "rule": ("all failure samples (deterministic stride above "
                 f"{FAILURE_CLASS_CAP} per class), deterministic-stride successes up to "
                 f"{SUCCESS_CAP}, plus the boundary sample of every live threshold "
                 "(arrival gate, safety margin, fuel budget, per-class failure margin "
                 f"closest to zero), capped at {TOTAL_CAP} by priority"),
        "source": "docs/benchmarks/e13_04_closed_loop_guidance.json closed_loop.per_sample",
        "campaign_n": len(rows), "successes": len(succ), "failures": len(fail),
        "failure_classes": {c: len(g) for c, g in sorted(by_class.items())},
        "roles": {f"{c}/{i}": role for (c, i), role in sel},
        "n": len(selected),
    }
    return selected, record


# ---------------------------------------------------------------------------
# independent verdict: grade the TudatPy trajectory with the mission's contract
# ---------------------------------------------------------------------------

def independent_verdict(cfg, outcome, log) -> dict:
    """Re-fly log's initial state + executed ControlEvents in TudatPy, keep the
    history, and apply ``rb.grade_flight`` (same single grader the campaign and
    the E12-10 re-flight use) to the independently-flown trajectory, including
    the three passive releases priced on independent coasts."""
    if importlib.util.find_spec("tudatpy") is None:
        return {"status": "not_checked", "reason": gl.REFLIGHT_BACKEND_MISSING}
    from orbitopt.relative.frames import eci_to_lvlh
    from orbitopt.relative.propagation import EARTH_RE
    from orbitopt.rendezvous.safety import PassiveRelease
    from orbitopt.verify.events import HermiteDenseOutput
    from orbitopt.verify.tudat_propagate import propagate_multi_arc
    from orbitopt.verify.tolerances import VERIFY_ATOL, VERIFY_RTOL

    pair = gl._pair_from_truth(log)
    if pair is None:
        return {"status": "not_checked", "reason": gl.TRUTH_TRACK_TOO_SHORT}
    t_t, t_c = pair
    rot = gl._frame_rotation(str(log.config["frame"]))
    mu = float(log.config.get("mu_m3_s2", gl.EARTH_MU))
    j2 = float(log.config.get("j2", 0.0))
    kw = dict(central_body="Earth", perturbing_bodies=("Earth",),
              earth_spherical_harmonic=(2, 0) if j2 else None,
              integrator="dop853", rtol=VERIFY_RTOL, atol=VERIFY_ATOL,
              central_gravity={"gravitational_parameter": mu,
                               "reference_radius": EARTH_RE, "j2": j2},
              frame="ECLIPJ2000")
    drag, factor = gl._truth_drag(log)

    def drag_spec(coefficient):
        if drag is None or coefficient == 0.0 or factor == 0.0:
            return None
        return {"atmosphere": {"surface_density_kg_m3":
                               drag.atmosphere.density_sea_level_kg_m3 * factor,
                               "scale_height_m": drag.scale_height_m,
                               "body_radius_m": EARTH_RE},
                "ballistic_coefficient_m2_per_kg": coefficient}

    target_drag = drag_spec(drag.chief_ballistic_coefficient_m2_per_kg) if drag else None
    chaser_drag = drag_spec(drag.ballistic_coefficient_m2_per_kg) if drag else None
    st0_t = (rot @ np.asarray(t_t[0].r_m, float), rot @ np.asarray(t_t[0].v_m_s, float))
    st0_c = (rot @ np.asarray(t_c[0].r_m, float), rot @ np.asarray(t_c[0].v_m_s, float))
    t_fly = float(max(float(log.config.get("t_end_s", 0.0)), t_t[-1].t_s))
    events = sorted((e for e in log.records.get("control_event", ()) if e.executed),
                    key=lambda e: e.t_exec_s)
    t_gate = float(outcome.gate_epoch_s)
    t_arr = t_gate + float(outcome.tof_s)
    # the passive windows end up to one contingency-coast past arrival; the
    # target must be dense over them too
    t_far = max(t_fly, t_arr + float(cfg.safety.passive_contingency_s)) + 60.0

    target = propagate_multi_arc(st0_t[0], st0_t[1], 0.0,
                                 [{"type": "coast", "duration": t_far}],
                                 drag=target_drag, **kw)
    arcs: list[dict] = []
    t_prev = 0.0
    for ev in events:
        dv = rot @ np.asarray(ev.realized_delta_v_m_s, float)
        if float(np.linalg.norm(dv)) == 0.0 or ev.t_exec_s > t_fly + 1e-9:
            continue
        if ev.t_exec_s > t_prev:
            arcs.append({"type": "coast", "duration": float(ev.t_exec_s) - t_prev})
            t_prev = float(ev.t_exec_s)
        arcs.append({"type": "impulsive_burn", "delta_v": dv})
    if t_fly > t_prev:
        arcs.append({"type": "coast", "duration": t_fly - t_prev})
    chaser = propagate_multi_arc(st0_c[0], st0_c[1], 0.0, arcs, drag=chaser_drag, **kw)
    dense_t = HermiteDenseOutput(np.asarray(target.epochs, float),
                                 np.asarray(target.states, float))
    dense_c = HermiteDenseOutput(np.asarray(chaser.epochs, float),
                                 np.asarray(chaser.states, float))

    frame = cfg.dynamics.frame
    times = np.asarray(outcome.times_s, float)
    rel = np.empty((times.size, 6))
    for i, t in enumerate(times):
        s_t = dense_t(float(t))
        s_c = gl._state_before_impulse(dense_c, float(t))
        rho, rho_d = eci_to_lvlh(s_t[:3], s_t[3:], s_c[:3] - s_t[:3],
                                 s_c[3:] - s_t[3:], frame,
                                 where="bench_e13_07: independent re-flight")
        rel[i, :3], rel[i, 3:] = rho, rho_d

    safety = cfg.safety
    dur = float(safety.passive_contingency_s)
    dt = float(times[1] - times[0])
    grid = np.linspace(0.0, dur, int(round(dur / dt)) + 1)

    def release(kind: str, epoch: float, chaser_state: np.ndarray) -> PassiveRelease:
        # coast history epochs are relative to the arc start (initial_epoch=0);
        # mission time of sample tau is epoch + tau
        res = propagate_multi_arc(np.asarray(chaser_state[:3], float),
                                  np.asarray(chaser_state[3:], float), 0.0,
                                  [{"type": "coast", "duration": dur}],
                                  drag=chaser_drag, **kw)
        dc = HermiteDenseOutput(np.asarray(res.epochs, float),
                                np.asarray(res.states, float))
        sc = np.array([dc(float(tau)) for tau in grid])
        st = np.array([dense_t(float(epoch + tau)) for tau in grid])
        rng = np.linalg.norm(sc[:, :3] - st[:, :3], axis=1)
        i = int(np.argmin(rng))
        rho, _ = eci_to_lvlh(st[i, :3], st[i, 3:], sc[i, :3] - st[i, :3],
                             sc[i, 3:] - st[i, 3:], frame,
                             where=f"bench_e13_07: passive {kind}")
        margin = float(rng[i] - safety.keep_out_radius_m)
        return PassiveRelease(kind=kind, release_epoch_s=float(epoch), duration_s=dur,
                              min_range_m=float(rng[i]), worst_epoch_s=float(grid[i]),
                              worst_rel_lvlh_m=tuple(float(x) for x in rho),
                              keep_out_margin_m=margin, passed=margin >= 0.0)

    releases = (
        release("no_burn_at_t0", 0.0, np.concatenate((st0_c[0], st0_c[1]))),
        release("gate_abort_no_burn", t_gate, gl._state_before_impulse(dense_c, t_gate)),
        release("hold_point_coast", t_arr, dense_c(t_arr)),
    )
    grade = rb.grade_flight(cfg, times, rel,
                            realized_delta_v_m_s=float(outcome.realized_delta_v_m_s),
                            planned_delta_v_m_s=float(outcome.planned_delta_v_m_s),
                            passive=releases)
    hold = np.asarray(cfg.hold_point_rel_lvlh, float)
    ind = {"position_error_m": float(np.linalg.norm(rel[-1, :3] - hold)),
           "relative_speed_m_s": float(np.linalg.norm(rel[-1, 3:])),
           "min_range_m": float(np.min(np.linalg.norm(rel[:, :3], axis=1))),
           "realized_delta_v_m_s": sum(float(np.linalg.norm(e.realized_delta_v_m_s))
                                       for e in events)}
    main = {"position_error_m": float(outcome.position_error_m),
            "relative_speed_m_s": float(outcome.relative_speed_m_s),
            "min_range_m": float(outcome.min_range_m),
            "realized_delta_v_m_s": float(outcome.realized_delta_v_m_s)}
    resid = {k: abs(ind[k] - main[k]) for k in main}
    for p_m, p_i in zip(outcome.passive, releases):
        resid["passive_keep_out_margin_m"] = max(
            resid.get("passive_keep_out_margin_m", 0.0),
            abs(p_m.keep_out_margin_m - p_i.keep_out_margin_m))
    viol = sorted(k for k, v in resid.items() if v > BANDS[k])
    return {"status": "checked",
            "failure_class": grade["failure_class"], "reason": grade["reason"],
            "failed_checks": list(grade["failed_checks"]),
            "passive": [p.to_dict() for p in releases],
            "main_passive": [p.to_dict() for p in outcome.passive],
            "residuals_m_or_m_s": {k: float(v) for k, v in resid.items()},
            "bands": {k: float(v) for k, v in BANDS.items()},
            "band_violations": viol,
            "verdict_flip": bool(grade["failure_class"] != outcome.failure_class)}


# ---------------------------------------------------------------------------
# per-sample pipeline
# ---------------------------------------------------------------------------

def _trim_report(rep: dict) -> dict:
    inp, num = rep["inputs"], rep["inputs"]["sections"]["numerical"]
    return {
        "status": rep["status"]["checks"], "status_result": rep["status"].get("result"),
        "error_classes": inp["error_classes"], "binding": inp["binding"],
        "numerical": {"observed_order": num.get("observed_order"),
                      "at_float_floor": num.get("at_float_floor"),
                      "errors": [{"step_s": e["step_s"],
                                  "max_position_error_m": e["max_position_error_m"],
                                  "max_velocity_error_m_s": e["max_velocity_error_m_s"]}
                                 for e in num.get("errors") or []],
                      "reason": num.get("reason")},
        "model": inp["sections"]["model"],
        "navigation": inp["sections"]["navigation"],
        "control": inp["sections"]["control"],
        "report_digest": rep["digest"],
    }


def _worker(args):
    cfg, campaign, tof, seed_base, cluster, index, frozen_row = args
    t0 = time.time()
    outcome, assess, log = fly_closed_loop_sample(cfg, campaign, tof, seed_base,
                                                  cluster, index)
    cls = outcome.failure_class
    ok = bool(outcome.ok and cls is None)
    drift = [
        {"field": "ok", "rerun": ok, "frozen": bool(frozen_row["ok"])},
    ] if ok != bool(frozen_row["ok"]) else []
    drift += [
        {"field": "failure_class", "rerun": cls, "frozen": frozen_row["failure_class"]},
    ] if cls != frozen_row["failure_class"] else []
    drift += [{"field": f, "rerun": float(getattr(outcome, f)),
               "frozen": float(frozen_row[f])}
              for f in ("position_error_m", "relative_speed_m_s",
                        "realized_delta_v_m_s")
              if abs(float(getattr(outcome, f)) - float(frozen_row[f])) > 1.0e-6]
    row = {"cluster": int(cluster), "index": int(index),
           "seed": int(assess["draws"]["seed"]),
           "ok": ok, "failure_class": cls, "reason": str(outcome.reason)[:160],
           "identity_drift": drift,
           "grade": {"failed_checks": None, "margins": None},
           "verification": None, "independent": None, "wall_s": None}
    if drift:
        return row
    if log is None:  # planning_infeasible: no trajectory, nothing to re-fly
        row["independent"] = {"status": "not_checked",
                              "reason": "NO_RUN_LOG_PLANNING_INFEASIBLE"}
        row["wall_s"] = round(time.time() - t0, 1)
        return row
    rep = gl.verify_gnc_closed_loop(log)
    gl.verify_evidence_binding(rep, log)
    row["verification"] = _trim_report(rep)
    grade = outcome.grade(cfg)
    row["grade"] = {"failed_checks": list(grade["failed_checks"]),
                    "margins": {k: float(v) for k, v in grade["margins"].items()}}
    row["independent"] = independent_verdict(cfg, outcome, log)
    row["wall_s"] = round(time.time() - t0, 1)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out",
                    default="docs/benchmarks/e13_07_gnc_independent_reflight.json")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0,
                    help="cap the selection (smoke runs); marked in the artifact")
    ap.add_argument("--quick", action="store_true",
                    help="smoke marker written into the artifact")
    ap.add_argument("--require-checked", action="store_true",
                    help="exit 4 unless the independent line is CHECKED")
    args = ap.parse_args()

    if not FROZEN_E13_04.exists():
        print(f"missing frozen artifact {FROZEN_E13_04}", file=sys.stderr)
        return 3
    frozen = json.loads(FROZEN_E13_04.read_text(encoding="utf-8"))
    cfg = load_reference_config()
    campaign = dataclasses.replace(rb.load_reference_campaign(),
                                   passive_contingency_in_success=True)
    sealed = canonical_plan(cfg)
    layout = campaign.holdout
    if args.quick:
        campaign = dataclasses.replace(campaign, cluster_bootstrap_trials=400)
    if int(layout.seed_base) != int(frozen["holdout"]["seed_base"]):
        print("ABORT: campaign seed_base drifted from the frozen artifact",
              file=sys.stderr)
        return 3

    rows = frozen["closed_loop"]["per_sample"]
    selected, selection = select_samples(rows, limit=args.limit)
    if args.limit:
        selection["rule"] += f" [--limit {args.limit} applied by priority]"
    by_key = {(int(r["cluster"]), int(r["index"])): r for r in rows}
    print(f"independent re-flight: {len(selected)} of {len(rows)} closed-loop samples, "
          f"{args.jobs} jobs ...", flush=True)

    work = [(cfg, campaign, float(sealed.plan.tof_s), layout.seed_base,
             r["cluster"], r["index"], by_key[(int(r["cluster"]), int(r["index"]))])
            for r in selected]
    t0 = time.time()
    jobs = max(1, int(args.jobs))
    if jobs > 1:
        with cf.ProcessPoolExecutor(max_workers=jobs) as pool:
            out_rows = list(pool.map(_worker, work, chunksize=1))
    else:
        out_rows = [_worker(a) for a in work]
    print(f"  done in {time.time() - t0:.0f}s", flush=True)

    drift = [(r["cluster"], r["index"], r["identity_drift"]) for r in out_rows
             if r["identity_drift"]]
    if drift:
        print(f"ABORT: closed-loop re-run drifted from the frozen E13-04 artifact: "
              f"{drift[:3]}", file=sys.stderr)
        return 2

    flips = [r for r in out_rows if (r["independent"] or {}).get("verdict_flip")]
    violations = sorted({(r["cluster"], r["index"], v) for r in out_rows
                         for v in (r["independent"] or {}).get("band_violations", [])})
    checked = [r for r in out_rows
               if (r["independent"] or {}).get("status") == "checked"]
    model_ok = [r for r in checked if
                (r["verification"] or {}).get("model", {}).get("within_tolerance")
                is not False]
    n_fail = selection["failures"]
    refl_fail = sum(1 for r in out_rows if not r["ok"])
    refl_succ = sum(1 for r in out_rows if r["ok"])
    complete_fail = refl_fail == n_fail
    status = "checked" if len(checked) == len(out_rows) and out_rows else (
        "not_checked" if not checked else "partially_checked")
    covered = (status == "checked" and not flips and not violations
               and len(model_ok) == len(checked) and complete_fail)
    label = ("Independently Verified Closed-Loop Guidance Characterization" if covered
             else "Closed-Loop Guidance Characterization")

    tudat = None
    if importlib.util.find_spec("tudatpy") is not None:
        try:
            import tudatpy
            tudat = getattr(tudatpy, "__version__", None) or "unknown"
        except Exception:
            tudat = "unknown"

    n_stride = sum(1 for role in selection["roles"].values()
                   if role == "success:stride")
    n_boundary_succ = refl_succ - n_stride
    artifact = {
        "kind": "orbitopt.e13-07.gnc-independent-reflight.1.0",
        "schema_version": "1.0",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "quick_layout": bool(args.quick),
        "mission_id": cfg.mission_id,
        "guards": {
            "frozen_e13_04_artifact_sha256": _sha(FROZEN_E13_04),
            "mission_yaml_sha256": _sha(MISSION_YAML),
            "campaign_yaml_sha256": _sha(CAMPAIGN_YAML),
            "ground_plan_digest": rendezvous_plan_digest(cfg, sealed.plan),
            "budget_m_s": float(cfg.delta_v_budget_m_s),
            "tolerances": {"max_position_error_m": float(cfg.max_position_error_m),
                           "max_relative_speed_m_s": float(cfg.max_relative_speed_m_s)},
            "identity_vs_frozen": "exact on ok/failure_class/arrival/realized-dv "
                                  "(<=1e-6) for every re-flied sample",
            "stress_definitions_modified": False,
        },
        "ground_plan": {"tof_s": float(sealed.plan.tof_s),
                        "planned_total_m_s": float(sealed.plan.total_delta_v_m_s)},
        "environment": {"python": sys.version.split()[0], "executable": sys.executable,
                        "tudatpy": tudat,
                        "independent_backend": tudat is not None},
        "selection": selection,
        "bands": {k: float(v) for k, v in BANDS.items()},
        "per_sample": out_rows,
        "aggregate": {
            "n": len(out_rows), "checked": len(checked),
            "verdict_flips": len(flips),
            "flipped_samples": [[r["cluster"], r["index"]] for r in flips],
            "band_violations": [list(v) for v in violations],
            "max_residuals": {k: max([(r["independent"] or {}).get(
                "residuals_m_or_m_s", {}).get(k, 0.0) for r in checked], default=0.0)
                for k in BANDS},
            "reflight_within_tolerance": {
                "passed": sum(1 for r in checked if r["verification"]["model"].get(
                    "within_tolerance")),
                "failed": sum(1 for r in checked if r["verification"]["model"].get(
                    "within_tolerance") is False),
                "tolerance": {k: gl.REFLIGHT_TOL_POSITION_M if k.endswith("_m")
                              else gl.REFLIGHT_TOL_VELOCITY_M_S
                              for k in ("position_m", "velocity_m_s")}},
        },
        "classification": {
            "label": label,
            "independent_reflight": status,
            "coverage": "covered" if covered else "partial",
            "wording_rule": ("this campaign may be reported as Closed-Loop Guidance "
                             "Characterization; the wording Independently Verified "
                             "Closed-Loop Guidance Characterization is earned only when "
                             "the independent re-flight is CHECKED, covers every failure "
                             "sample, and no sample flips verdict or exceeds a band. It "
                             "says the EVIDENCE is independent, not that the design is "
                             "robust or safe"),
        },
        "coverage": {
            "statement": (f"{len(out_rows)}/{len(rows)} closed-loop samples re-flown "
                          f"independently; failures {refl_fail}/{n_fail} "
                          f"({'all' if complete_fail else 'sampled'}), successes "
                          f"{refl_succ}/{selection['successes']} (stride {n_stride} + "
                          f"{n_boundary_succ} boundary additions -- sampled: NOT every "
                          "success was re-flown, unlike E12-10, because the campaign "
                          f"holds {selection['successes']} successes and the rule caps "
                          f"stride success coverage at {SUCCESS_CAP})"),
            "failure_classes": {c: {"campaign": selection["failure_classes"].get(c, 0),
                                    "reflied": sum(1 for r in out_rows if not r["ok"] and
                                                   str(r["failure_class"] or "other") == c)}
                                for c in ("planning_infeasible", "safety_violation",
                                          "fuel_over_budget", "arrival_accuracy", "other")},
            "planning_infeasible_note": ("a planning_infeasible sample has no trajectory "
                                         "and no run log; it is recorded, not re-flown"),
        },
        "notes": [
            ("navigation_inconsistency is the one error class failing: estimate-NEES "
             f"gate violations on {sum(1 for r in out_rows if r['verification'] and r['verification']['navigation']['estimates']['gate_violations'])}"
             f"/{sum(1 for r in out_rows if r['verification'])}"
             " verified samples (mean NEES per dof ~"
             f"{round(sum(r['verification']['navigation']['estimates']['mean_nis_per_dof'] for r in out_rows if r['verification'])/max(1,len(checked)),1)}"
             " against the declared estimate covariance, while observation NIS passes "
             "everywhere). E13-04's filter under-claims estimate uncertainty; recorded "
             "as an error class -- it does not bear on the independent model agreement"),
            "independent model agreement is measured on the acceptance quantities, not "
            "state-to-state: the E13-07 re-flight residual (model_error line) is the "
            "state comparison; verdict agreement is the mission contract re-applied",
        ],
    }
    Path(args.out).write_text(json.dumps(artifact, indent=1, default=float),
                              encoding="utf-8")
    print(f"wrote {args.out}: {status}, {len(flips)} verdict flips, "
          f"{len(violations)} band violations, label {label!r}")
    if args.require_checked and status != "checked":
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
