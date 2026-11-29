"""The E15-10 llm-al arm's provider side: the stall prompt, the reply schema, the clamps and the estimate.

The campaign loop in ``src`` owns the adaptive hook — when the proposer is called, what state it is handed,
and that a proposal wins only by the same score as any pool row. This module owns the provider half of the
same arm: the exact request built from the campaign state (``request_for``), the JSON schema the reply is
validated against through ``generate_structured``'s repair loop, the clamping of proposed rows into the
window, and — the gate's other half — the pre-approval estimate: the worst-case reservation of every call
the campaign would schedule, priced under the same rule the ledger charges before a call is made.

The provider stack is the E14 one, unchanged: ``e14_llm.context_from_env`` builds the live provider and the
campaign-wide hard stop from ``LLM_*`` plus ``LLM_CAMPAIGN_MAX_CALLS``/``LLM_CAMPAIGN_MAX_USD``; ``cell()``
wraps it in a cassette and a per-cell meter. No call happens here unless a caller supplies a live provider,
and none is supplied while the user's cost-cap confirmation is outstanding (the task's acceptance gate).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e14_llm as L  # noqa: E402

MAX_POINTS = 4
MAX_TOKENS = 400
"""The protocol's cap: at most four points per reply, at most 400 output tokens per call."""


def points_schema(dimension: int) -> dict:
    """The reply contract: ``{"points": [[...]], "rationale": "..."}``, at most MAX_POINTS rows.

    The schema shape-checks only — a row of exactly ``dimension`` numbers, so the repair loop fires on a
    wrong-length row — and deliberately does not bound the values: a model that nudges a point just past the
    window edge is clamped back in by :func:`clamp_points` rather than trapped in a repair retry.
    """
    return {"type": "object",
            "properties": {"points": {"type": "array", "maxItems": MAX_POINTS,
                                      "items": {"type": "array", "minItems": dimension, "maxItems": dimension,
                                                "items": {"type": "number"}}},
                           "rationale": {"type": "string"}},
            "required": ["points"]}


def system_prompt() -> str:
    return ("You advise an expensive black-box optimisation campaign: every evaluation of the true model is a "
            "costly simulation. The campaign's own selector has stalled — its last purchases no longer improve "
            "the best observation — and it asks you, once, for designs that could break the plateau. The inputs "
            "are given normalised to [0, 1]; reply with one JSON object {\"points\": [[v0, v1, ...], ...], "
            "\"rationale\": \"...\"} of at most 4 points inside the unit cube, none equal to an observation "
            "listed back to you, and one sentence of why. A point still has to beat the campaign's own "
            "candidates on its score to be evaluated: you suggest, the selector decides.")


def user_prompt(state) -> str:
    """The campaign state as the prompt's user turn: window, incumbent, stall, and the observation table."""
    window = state["window"]
    lines = [f"Model {state['model_id']}, output {state['output']} (minimise), inputs in the order "
             f"{', '.join(window['names'])}, units {', '.join(window['unit'])}.",
             f"Incumbent best value {state['incumbent']:.6g}; data scale {state['data_scale']:.3g}; stalled "
             f"{state['stalled']} top-rung purchases; posterior std max {state['posterior_std_max']:.3g}.",
             f"Budget {state['budget']:.0f}, spent {state['spent']:.0f}. Reply: JSON only."]
    rows = state["observations"]
    header = "observed (inputs normalised to [0,1], then value):"
    table = [header]
    for row in rows:
        normalised = [(v - low) / (high - low) for v, low, high
                      in zip(row["inputs"], window["lower_si"], window["upper_si"])]
        table.append(" ".join(f"{v:.4f}" for v in normalised) + f" -> {row['value']:.6g} ({row['fidelity']})")
    lines.append("\n".join(table))
    return "\n\n".join(lines)


def request_for(state, *, max_tokens: int = MAX_TOKENS):
    """The exact ChatRequest this state would send — the same object a live call would put on the wire."""
    from orbitopt.agent.providers import ChatRequest, Message
    messages = [Message("system", system_prompt()), Message("user", user_prompt(state))]
    return ChatRequest(tuple(messages), int(max_tokens), 0.0, None, response_schema=points_schema(len(
        state["window"]["names"])))


def wire_chars(request) -> int:
    """Characters of the request body as the DeepSeek preset would send it (the estimate's measuring rule)."""
    from orbitopt.agent.providers import DeepSeekProvider
    body = DeepSeekProvider("deepseek-flash", "http://unused").request_body(request)
    return sum(len(m["content"] or "") for m in body["messages"])


def clamp_points(parsed, window) -> list[dict]:
    """Unit-cube rows mapped into the window's SI box and clamped in it, wrong-shaped rows dropped."""
    rows = []
    for point in (parsed or {}).get("points") or []:
        try:
            values = [float(v) for v in point]
        except (TypeError, ValueError):
            continue
        if len(values) != len(window["names"]):
            continue
        rows.append({name: low + min(1.0, max(0.0, value)) * (high - low) for name, value, low, high
                     in zip(window["names"], values, window["lower_si"], window["upper_si"])})
    return rows[:MAX_POINTS]


class StallProposer:
    """The ``proposer`` the llm-al campaign hands ``run_autonomous``: state in, unit-cube SI rows out.

    One provider call per invocation through ``generate_structured`` (one repair retry included), so the
    cell meter and the campaign ledger see every attempt. A persistent structured-output failure or a
    refused call is raised to the campaign loop, which counts it as a failed call and keeps running: the
    hook may stall the arm, never crash the science.
    """

    def __init__(self, provider, *, seed: int = 0, max_tokens: int = MAX_TOKENS):
        self.provider = provider
        self.seed = int(seed)
        self.max_tokens = int(max_tokens)

    def __call__(self, state) -> list[dict]:
        request = request_for(state, max_tokens=self.max_tokens)
        reply = self.provider.generate_structured(request.messages, request.response_schema,
                                                 max_tokens=self.max_tokens, temperature=0.0, seed=self.seed)
        return clamp_points(reply.parsed, state["window"])


def record_hook(collector: list) -> callable:
    """A proposer that never calls a provider: it records the state and proposes nothing.

    Run the plain AL arm with this hook and the campaign walks the same path the llm-al arm walks when the
    LLM's help buys nothing, and every recorded state is a call the live arm would have scheduled — exactly
    the states the pre-approval estimate prices."""
    def hook(state):
        collector.append(dict(state))
        return []
    return hook


def estimate_states(states, *, model: str = "deepseek-flash") -> dict:
    """Worst-case reservation of every scheduled call: tokens at the ledger's own rule, USD at peak price."""
    price = L.PRICES_USD_PER_MTOK[model]
    per_call = []
    for state in states:
        request = request_for(state)
        chars = wire_chars(request)
        body = len(json.dumps(request.to_dict()))
        prompt_tokens = body / L.CHARS_PER_TOKEN_FLOOR
        usd = (prompt_tokens * price["cache_miss"] + MAX_TOKENS * price["output"]) / 1e6
        per_call.append({"wire_chars": int(chars), "prompt_tokens_reserved": float(prompt_tokens),
                         "usd_reserved": float(usd)})
    return {"calls": len(per_call), "usd_reserved_total": float(math.fsum(c["usd_reserved"] for c in per_call)),
            "usd_reserved_max_single": max((c["usd_reserved"] for c in per_call), default=0.0),
            "wire_chars_mean": float(sum(c["wire_chars"] for c in per_call) / len(per_call)) if per_call else 0.0,
            "per_call": per_call, "price_usd_per_mtok": dict(price),
            "price_source": L.PRICE_SOURCE}
