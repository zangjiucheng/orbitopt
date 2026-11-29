"""E13-06b (task #455): post-abort keep-out safety -- baseline supervision
versus the abort-on-unsafe-coast + safe-abort-burn policy, paired on
identical draws.

The E13-06 campaign showed detection and post-abort safety are different
properties: every real truth violation was aborted (0 missed) yet only
155/264 post-abort coasts stayed outside the keep-out sphere. This bench
flies the same holdout draws (seed base 20 000 000, the same inertial
LOS-shrink navigation fault from t = 60 s) under two faulted supervisor
policies and one clean regression arm:

* ``fault_baseline``  -- the E13-06 default (passive gates suppress);
* ``fault_improved``  -- ``abort_on_unsafe_coast=True`` plus a
  ``abort_burn_max_m_s``-capped separation burn planned at the abort tick
  against the covariance-inflated coast prediction;
* ``clean_improved``  -- improved policy with no fault injected (a clean
  flight must still not be touched).

Detection and post-abort safety are reported separately (overall and per
cluster, Wilson 95% intervals): detection as missed-alarm counts against
truth violation intervals, safety as the E12-04 keep-out check re-graded on
the flown truth samples after the first abort -- the keep-out definition is
untouched in both arms. The paired improvement is tested with an exact
McNemar test on the per-sample keep-out outcome. False-alarm rates are
reported for both faulted arms.

    PYTHONPATH=src python benchmarks/bench_e13_06b_post_abort_safety.py \
        --jobs 8 -o docs/benchmarks/e13_06b_post_abort_safety.json

(~1 h at 8 jobs on the full holdout, three arms; use --quick for a smoke
layout.)"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.rendezvous import canonical_plan, load_reference_config
from orbitopt.rendezvous import robustness as rb
from orbitopt.rendezvous.gnc_campaign import fly_closed_loop_sample
from orbitopt.gnc.supervisor import SupervisorConfig

MISSION_YAML = REPO / "src/orbitopt/data/leo_rdv_001.yaml"
CAMPAIGN_YAML = REPO / "src/orbitopt/data/leo_rdv_001_robustness.yaml"
FAULT_D_M = 7500.0
FAULT_T_ONSET_S = 60.0
BURN_CAP_DEFAULT = 1.0

ARMS = ("fault_baseline", "fault_improved", "clean_improved")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _los_shrink_hook(d_m: float, t_onset_s: float):
    import dataclasses as dc

    def hook(obs):
        if obs.t_sample_s < t_onset_s:
            return obs
        r = np.asarray(obs.relative_state.r_rel_m, dtype=float)
        rng = float(np.linalg.norm(r))
        shrunk = r * max(rng - d_m, 10.0) / rng
        rs = dc.replace(obs.relative_state, r_rel_m=tuple(float(x) for x in shrunk))
        return dc.replace(obs, relative_state=rs)
    return hook


def _arm_config(arm: str, burn_cap: float) -> SupervisorConfig:
    if arm == "fault_baseline":
        return SupervisorConfig()
    return SupervisorConfig(abort_on_unsafe_coast=True, abort_burn_max_m_s=burn_cap)


def _worker(args):
    cfg, campaign, tof, seed_base, cluster, index, arm, burn_cap = args
    t0 = time.time()
    outcome, assess, _log = fly_closed_loop_sample(
        cfg, campaign, tof, seed_base, cluster, index,
        supervisor=_arm_config(arm, burn_cap),
        observation_hook=_los_shrink_hook(FAULT_D_M, FAULT_T_ONSET_S)
        if arm.startswith("fault") else None)
    rec = assess["supervision"]
    score = rec["score"]
    post = rec["post_abort"]
    burns = rec["burns"]
    return {
        "arm": arm,
        "cluster": int(cluster),
        "index": int(index),
        "seed": int(assess["draws"]["seed"]),
        "ok": bool(outcome.ok and outcome.failure_class is None),
        "failure_class": outcome.failure_class,
        "final_state": rec["final_state"],
        "aborted": bool(post["aborted"]),
        "t_abort_s": post["t_abort_s"],
        "post_covered": bool(post.get("covered", False)),
        "keep_out_min_margin_m": post.get("keep_out_min_margin_m"),
        "keep_out_violations": int(post.get("keep_out_violations", 0)),
        "keep_out_passed": bool(post.get("keep_out_passed", True)),
        "truth_violation_intervals": score["counts"]["violation_intervals"],
        "missed": score["counts"]["missed"],
        "false_alarms": score["counts"]["false_alarms"],
        "n_burns": len(burns),
        "burn_dv_m_s": float(sum(b["dv_m_s"] for b in burns)),
        "wall_s": round(time.time() - t0, 1),
    }


def _wilson(k: int, n: int, level: float = 0.95) -> dict:
    from scipy.stats import norm

    if n == 0:
        return {"lower": float("nan"), "upper": float("nan"), "n": 0}
    z = float(norm.ppf(0.5 + level / 2.0))
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / d
    return {"n": n, "rate": p, "lower": max(0.0, c - h), "upper": min(1.0, c + h)}


def _mcnemar(rows_a, rows_b) -> dict:
    """Exact two-sided McNemar on paired binary outcomes (b: fail in a, pass
    in b; c: pass in a, fail in b), restricted to samples aborted in at least
    one arm; samples aborted in neither count as pass/pass."""
    a = {(r["cluster"], r["index"]): r for r in rows_a}
    b = {(r["cluster"], r["index"]): r for r in rows_b}
    keys = sorted(set(a) | set(b))
    both = sum(1 for k in keys if a[k]["keep_out_passed"] and b[k]["keep_out_passed"])
    b_only = sum(1 for k in keys if not a[k]["keep_out_passed"] and b[k]["keep_out_passed"])
    c_only = sum(1 for k in keys if a[k]["keep_out_passed"] and not b[k]["keep_out_passed"])
    neither = len(keys) - both - b_only - c_only
    out = {"n_paired": len(keys), "pass_pass": both, "fail_to_pass": b_only,
           "pass_to_fail": c_only, "fail_fail": neither}
    if b_only + c_only > 0:
        from scipy.stats import binomtest

        out["p_value"] = float(binomtest(min(b_only, c_only), b_only + c_only, 0.5).pvalue)
    else:
        out["p_value"] = 1.0
    return out


def _detection(rows) -> dict:
    vio = sum(r["truth_violation_intervals"] for r in rows)
    missed = sum(r["missed"] for r in rows)
    return {"truth_violation_intervals": vio, "missed": missed,
            "miss_rate": _wilson(missed, vio),
            "detection_success": vio == 0}


def _safety(rows) -> dict:
    aborted = [r for r in rows if r["aborted"]]
    passed = sum(1 for r in aborted if r["keep_out_passed"])
    covered = sum(1 for r in aborted if r["post_covered"])
    return {"aborted_samples": len(aborted), "keep_out_passed": passed,
            "post_abort_safety": _wilson(passed, len(aborted)),
            "full_contingency_covered": covered}


def _false_alarms(rows) -> dict:
    fa_samples = sum(1 for r in rows if r["false_alarms"])
    return {"false_alarm_samples": fa_samples,
            "false_alarm_rate_per_sample": _wilson(fa_samples, len(rows)),
            "false_alarm_intervals": sum(r["false_alarms"] for r in rows)}


def _aggregate(rows) -> dict:
    return {
        "n": len(rows),
        "final_states": {s: sum(1 for r in rows if r["final_state"] == s)
                         for s in sorted({r["final_state"] for r in rows})},
        "burns": {"samples_with_burn": sum(1 for r in rows if r["n_burns"]),
                  "total_dv_m_s": round(sum(r["burn_dv_m_s"] for r in rows), 3)},
        **_detection(rows), **_safety(rows), **_false_alarms(rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out",
                    default="docs/benchmarks/e13_06b_post_abort_safety.json")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--burn-cap", type=float, default=BURN_CAP_DEFAULT,
                    help="abort burn cap in m/s for the improved arms")
    ap.add_argument("--quick", action="store_true",
                    help="small layout for smoke runs; marked in the artifact")
    args = ap.parse_args()

    cfg = load_reference_config()
    campaign = dataclasses.replace(rb.load_reference_campaign(),
                                   passive_contingency_in_success=True)
    if args.quick:
        campaign = dataclasses.replace(
            campaign,
            train=dataclasses.replace(campaign.train, n_clusters=2, samples_per_cluster=4),
            holdout=dataclasses.replace(campaign.holdout, n_clusters=2, samples_per_cluster=4))
    sealed = canonical_plan(cfg)
    tof = float(sealed.plan.tof_s)
    layout = campaign.holdout
    jobs = max(1, int(args.jobs))
    burn_cap = float(args.burn_cap)

    work = [(cfg, campaign, tof, layout.seed_base, c, i, arm, burn_cap)
            for arm in ARMS
            for c in range(layout.n_clusters) for i in range(layout.samples_per_cluster)]
    print(f"post-abort safety campaign: {len(work)} flights "
          f"({layout.n_clusters} x {layout.samples_per_cluster} x {len(ARMS)} arms) "
          f"at {jobs} jobs ...", flush=True)
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor

    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(_worker, work, chunksize=max(1, len(work) // (4 * jobs))))
    else:
        rows = [_worker(a) for a in work]
    rows.sort(key=lambda r: (r["arm"], r["cluster"], r["index"]))
    print(f"  {len(rows)} flights in {time.time() - t0:.0f}s", flush=True)

    by = {arm: [r for r in rows if r["arm"] == arm] for arm in ARMS}
    agg = {arm: _aggregate(rs) for arm, rs in by.items()}
    per_cluster = {}
    for c in range(layout.n_clusters):
        entry = {}
        for arm in ARMS:
            rs = [r for r in by[arm] if r["cluster"] == c]
            entry[arm] = {"detection": _detection(rs), "safety": _safety(rs),
                          "false_alarms": _false_alarms(rs)}
        entry["mcnemar_paired"] = _mcnemar(
            [r for r in by["fault_baseline"] if r["cluster"] == c],
            [r for r in by["fault_improved"] if r["cluster"] == c])
        per_cluster[str(c)] = entry

    result = {
        "kind": "orbitopt.e13-06b.post-abort-safety.1.0",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "quick_layout": bool(args.quick),
        "mission_id": cfg.mission_id,
        "mission_yaml_sha256": _sha(MISSION_YAML),
        "campaign_yaml_sha256": _sha(CAMPAIGN_YAML),
        "holdout": {"seed_base": layout.seed_base, "n_clusters": layout.n_clusters,
                    "samples_per_cluster": layout.samples_per_cluster, "n": layout.n},
        "ground_plan": {"tof_s": tof,
                        "planned_total_m_s": float(sealed.plan.total_delta_v_m_s)},
        "nav_fault": {"kind": "inertial_los_shrink", "delta_m": FAULT_D_M,
                      "t_onset_s": FAULT_T_ONSET_S,
                      "note": "measurements only; truth plant and log keep the truth"},
        "arms": {
            "fault_baseline": {"supervisor": {"abort_on_unsafe_coast": False,
                                              "abort_burn_max_m_s": 0.0},
                               "note": "E13-06 default"},
            "fault_improved": {"supervisor": {"abort_on_unsafe_coast": True,
                                              "abort_burn_max_m_s": burn_cap},
                               "note": "unsafe coast aborts, with capped separation burn"},
            "clean_improved": {"supervisor": {"abort_on_unsafe_coast": True,
                                              "abort_burn_max_m_s": burn_cap},
                               "note": "improved policy, no fault injected"},
        },
        "summary": agg,
        "per_cluster": per_cluster,
        "mcnemar_paired": _mcnemar(by["fault_baseline"], by["fault_improved"]),
        "keep_out_definition": {
            "source": "orbitopt.rendezvous.safety.evaluate_trajectory_safety",
            "note": "identical in both arms, graded on flown truth samples after "
                    "the first abort epoch; unchanged since E13-06"},
        "per_sample": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")

    for arm in ARMS:
        a = agg[arm]
        print(f"{arm:>15}: n={a['n']} vio={a['truth_violation_intervals']} "
              f"missed={a['missed']} aborted={a['aborted_samples']} "
              f"post_abort_pass={a['keep_out_passed']} "
              f"fa_samples={a['false_alarm_samples']} "
              f"burns={a['burns']['samples_with_burn']}")
    m = result["mcnemar_paired"]
    print(f"mcnemar: {m['fail_to_pass']} fail->pass, {m['pass_to_fail']} pass->fail, "
          f"p={m['p_value']:.3g}")
    print(f"artifact -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
