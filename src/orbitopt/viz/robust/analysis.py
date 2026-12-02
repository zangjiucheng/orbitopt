"""Qt-free read models over a stored robust experiment, so every panel renders from bytes (E16-09).

Nothing here evaluates a model: histograms, CDFs, tail risks, Pareto points,
worst-case scenario rows, sensitivity rows and verification badges are derived
from the sealed run directories and the validation sample block written by
``studio.run_experiment``. The distribution panels therefore show the same
numbers the run wrote, and a replay appends a new point rather than editing
the old one.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

ALPHAS = (0.9, 0.95)


def tail_summary(values: list[float], alphas: tuple[float, ...] = ALPHAS, bins: int = 24) -> dict[str, Any]:
    """Count, mean, sd, extremes, VaR/CVaR at ``alphas``, a histogram and the empirical CDF.

    VaR is the empirical ``alpha``-quantile of the output objective and CVaR
    the mean of the values at or beyond it; both are order statistics of the
    stored sample, not a fitted law.
    """
    import numpy as np

    data = np.asarray(sorted(float(v) for v in values if v == v), dtype=float)
    if data.size == 0:
        return {"count": 0}
    mean = float(data.mean())
    sd = float(data.std(ddof=1)) if data.size > 1 else 0.0
    counts, edges = np.histogram(data, bins=min(int(bins), max(1, int(math.sqrt(data.size)))))
    ranks = np.arange(data.size) if data.size <= 256 else np.linspace(0, data.size - 1, 256).astype(int)
    grid = data[ranks]
    tails = {}
    for alpha in alphas:
        var = float(np.quantile(data, float(alpha)))
        tail = data[data >= var]
        tails[str(alpha)] = {"var": var, "cvar": float(tail.mean()) if tail.size else var,
                            "tail_count": int(tail.size)}
    return {"count": int(data.size), "mean": mean, "sd": sd, "min": float(data.min()), "max": float(data.max()),
            "tails": tails, "histogram": {"edges": [float(e) for e in edges], "counts": [int(c) for c in counts]},
            "cdf": {"x": [float(v) for v in grid], "p": [float((r + 1) / data.size) for r in ranks]}}


def compare_summaries(det: Mapping[str, Any], rob: Mapping[str, Any], alpha: float = 0.95) -> dict[str, Any]:
    """The deltas a nominal-vs-robust overlay prints: mean, sd and the chosen tail risk."""
    if det.get("count", 0) == 0 or rob.get("count", 0) == 0:
        return {"available": False}
    key = str(alpha)
    det_tail = det["tails"].get(key) or {}
    rob_tail = rob["tails"].get(key) or {}
    return {"available": True, "alpha": float(alpha),
            "mean": {"deterministic": det["mean"], "robust": rob["mean"], "delta": rob["mean"] - det["mean"]},
            "sd": {"deterministic": det["sd"], "robust": rob["sd"], "delta": rob["sd"] - det["sd"]},
            "var": {"deterministic": det_tail.get("var"), "robust": rob_tail.get("var"),
                    "delta": (rob_tail.get("var", 0.0) or 0.0) - (det_tail.get("var", 0.0) or 0.0)},
            "cvar": {"deterministic": det_tail.get("cvar"), "robust": rob_tail.get("cvar"),
                     "delta": (rob_tail.get("cvar", 0.0) or 0.0) - (det_tail.get("cvar", 0.0) or 0.0)}}


def pareto_points(view: Mapping[str, Any]) -> dict[str, Any]:
    """One ``(nominal, robust)`` point per design of one experiment, plus a Pareto verdict.

    The nominal coordinate is the objective at nominal parameters, the robust
    coordinate the validation-tail estimate; the two designs of one experiment
    form the frontier the panel draws, and whichever dominates the other in
    both coordinates wins outright.
    """
    det, rob = view.get("deterministic") or {}, view.get("robust") or {}
    points = [{"label": "deterministic", "nominal": det.get("nominal_objective"),
               "robust": det.get("robust_objective"), "x": det.get("x")},
              {"label": "robust", "nominal": rob.get("nominal_objective"),
               "robust": rob.get("robust_objective"), "x": rob.get("x")}]
    points = [p for p in points if p["nominal"] is not None and p["robust"] is not None]
    for point in points:
        point["dominated_by"] = [other["label"] for other in points if other is not point
                                 and other["nominal"] <= point["nominal"] and other["robust"] <= point["robust"]
                                 and (other["nominal"] < point["nominal"] or other["robust"] < point["robust"])]
    return {"points": points, "sense": view.get("sense", "minimize")}


def worst_case_rows(result: Mapping[str, Any], nominals: Mapping[str, float]) -> list[dict[str, Any]]:
    """The worst-case scenarios the robust solver recorded, one row per scored item.

    Read from the sealed ``result.json`` evidence (E16-04 exposes ``xi*(x*)``
    there); ``deviation`` is each axis against the parameter nominal, which is
    the attribution the "which uncertainty hurts" panel prints.
    """
    rows = []
    for item in result.get("evidence", []):
        scenarios = (item.get("data") or {}).get("scenarios") or {}
        for key, xi in sorted(scenarios.items()):
            kind, _, name = key.partition("/")
            for axis, value in sorted(xi.items()):
                nominal = nominals.get(axis)
                rows.append({"item": f"{kind} {name}", "axis": axis, "worst": float(value),
                             "nominal": nominal, "deviation": None if nominal is None
                             else float(value) - float(nominal)})
    return rows


def sensitivity_rows(validation: Mapping[str, Any]) -> dict[str, Any]:
    """Per-axis attribution of the output objective's spread at the robust design.

    Prefers the stored Saltelli first-order indices (S1, the share of variance
    that axis carries alone); falls back to the stored standardized gradient
    when the experiment stored no Saltelli block. Never recomputes anything.
    """
    salt = validation.get("saltelli") or {}
    names = validation.get("names") or []
    if salt.get("first_order"):
        order = sorted(names, key=lambda n: -salt["first_order"].get(n, 0.0))
        return {"method": "saltelli-first-order", "note": "share of output variance on the design's own sample",
                "rows": [{"axis": n, "score": float(salt["first_order"].get(n, 0.0))} for n in order]}
    grad = validation.get("gradient") or {}
    if grad:
        order = sorted(names, key=lambda n: -abs(grad.get(n, 0.0)))
        return {"method": "standardized-gradient", "note": "d(objective)/d(parameter) x distribution sd at nominal",
                "rows": [{"axis": n, "score": float(grad.get(n, 0.0))} for n in order]}
    return {"method": "none", "note": "the experiment stored no attribution", "rows": []}


def verification_badges(view: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The badge rows: one verdict per side, then each side's four statuses under that side's name.

    The deterministic statuses are the live guard's; the robust ones are
    ``studio.verify_robust_artifact``'s grades. Each row names its side, so a
    converged deterministic baseline never reads as the robust run's status.
    """
    badges = []
    for side in ("deterministic", "robust"):
        run = view.get(side) or {}
        badges.append({"run": side, "verdict": run.get("verdict", "unassessed"),
                       "digest": (run.get("manifest_digest") or "")[:12],
                       "note": run.get("verdict_note", "")})
    sides = (("deterministic", (view.get("verification") or {}).get("statuses")),
             ("robust", (view.get("robust") or {}).get("grades")))
    for side, statuses in sides:
        for name, status in (statuses or {}).items():
            detail = status if isinstance(status, Mapping) else {"outcome": "passed" if status else "failed"}
            badges.append({"run": f"{side}: {name}", "verdict": detail.get("outcome", "not_assessed"),
                           "digest": "", "note": detail.get("reason", "")})
    return badges
