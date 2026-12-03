"""Read-model rows for the environment comparison page (E20-09).

Every panel renders from the sealed artifacts via these functions -- the
page never re-derives a force, an interval or a divergence here, mirroring
the Robust Studio's rule that panels read and cores compute.
"""
from __future__ import annotations

from typing import Any


def stack_view(view: dict[str, Any], label: str) -> dict[str, Any]:
    return next(s for s in view["series"]["stacks"] if s["label"] == label)


def stack_labels(view: dict[str, Any]) -> list[str]:
    return [s["label"] for s in view["series"]["stacks"]]


def waterfall_rows(view: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per model that any stack enabled, with the mean and peak
    magnitude each stack saw from it, and the model's share of that stack's
    mean total acceleration -- the error budget of the stack, per member."""
    rows: dict[str, dict[str, Any]] = {}
    for stack in view["series"]["stacks"]:
        totals = stack["total_a_m_s2"]
        mean_total = sum(t for t in totals) / max(len(totals), 1)
        for trace in stack["models"]:
            values = [a for a in trace["a_m_s2"] if a is not None]
            row = rows.setdefault(trace["model"], {"model": trace["model"], "per_stack": {}})
            row["per_stack"][stack["label"]] = {
                "mean": sum(values) / len(values) if values else None,
                "max": max(values) if values else None,
                "share": (sum(values) / len(values) / mean_total) if values and mean_total > 0.0 else None,
                "declined": len(trace["a_m_s2"]) - len(values)}
    order = [m for s in view["series"]["stacks"] for m in (t["model"] for t in s["models"])]
    return [rows[model_id] for model_id in dict.fromkeys(order)]


def divergence_rows(view: dict[str, Any]) -> list[dict[str, Any]]:
    """Per compared pair: the terminal and peak RIC divergence, in metres
    and m/s -- the error budget of the *choice* between the two stacks."""
    rows = []
    for pair in view["series"]["pairs"]:
        dr, dv = pair["ric_dr_m"], pair["ric_dv_m_s"]

        def peak(component):
            return max((abs(c) for c in component), default=0.0)

        rows.append({"pair": f"{pair['other']}-vs-{pair['reference']}",
                     "dr_end": dr["radial"][-1] if dr["radial"] else 0.0,
                     "peak_radial": peak(dr["radial"]), "peak_intrack": peak(dr["intrack"]),
                     "peak_cross": peak(dr["cross"]),
                     "peak_norm": max((peak(dr["radial"]), peak(dr["intrack"]), peak(dr["cross"]))),
                     "peak_dv": max((abs(dv["radial"][k]) + abs(dv["intrack"][k]) + abs(dv["cross"][k])
                                     for k in range(len(dv["radial"]))), default=0.0)})
    return rows


def eclipse_rows(view: dict[str, Any]) -> list[dict[str, Any]]:
    """Every shadow transit: stack, window, minutes in shadow."""
    return [{"label": interval["label"], "start_s": interval["start_s"], "end_s": interval["end_s"],
             "minutes": (interval["end_s"] - interval["start_s"]) / 60.0}
            for interval in view["series"]["eclipse_intervals"]]


def density_summary(view: dict[str, Any]) -> list[dict[str, Any]]:
    """min / mean / max density each stack flew through (kg/m3), or None
    for a stack whose models describe no atmosphere."""
    rows = []
    for stack in view["series"]["stacks"]:
        values = [rho for rho in stack["density_kg_m3"] if rho is not None]
        rows.append({"label": stack["label"],
                     "min": min(values) if values else None,
                     "mean": sum(values) / len(values) if values else None,
                     "max": max(values) if values else None})
    return rows


def verification_rows(view: dict[str, Any]) -> list[dict[str, Any]]:
    """The sealed stacks: label, scenario, the space-weather indices the
    scenario put on every sample (``None`` for a 1.0 record, which sealed
    none), canonical digest, and whether the live registry still agrees
    with the sealed configuration."""
    record = view["record"]
    return [{"label": stack["label"], "scenario": stack["scenario"],
             "space_weather": stack.get("space_weather"), "digest": stack["digest"],
             "match": "sealed" if view["digests_match"] else "drifted"} for stack in record["stacks"]]
