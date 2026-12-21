"""R02-06 preflight: prove, before any model call, whether the frozen campaign v6
provider wave can run on this checkout/host.

Experiment only. No provider call is made and no shard, cassette or ledger is
written. The frozen protocol (``benchmarks/results/e14-v6/freeze.json``,
``e14-10-campaign/6``) pins the provider, so the gates mirror the guards the
scored runner already enforces, without importing ``e14_common`` (numpy):

* freeze seal and protocol digest still match ``freeze.json``;
* ``LLM_API_KEY`` is set (the campaign reads only the ``LLM_*`` variables via
  ``orbitopt.llm_env``; ``DEEPSEEK_API_KEY`` / ``OPENROUTER_API_KEY`` /
  ``GEMINI_API_KEY`` are not substitutes);
* the ``LLM_*`` provider, if configured, is exactly the frozen one
  (``check_provider`` in ``benchmarks/e14_common.py``): kind, model, base URL;
* the code digest of this tree equals the frozen one
  (``check_freeze``); pass ``--code-digest`` from ``bench_e14_end_to_end.py
  plan`` on a numpy-equipped host, or let the script try ``e14_common``;
* the cost cap in force (user decision 2026-11-29, recorded in
  ``launchers/run-provider-shards-local.sh``) is present in that launcher:
  $5.00 and 14 210 calls.

Exit 0 when every gate passes, 2 when a gate blocks the run (a negative
result, retained by the caller in the report), 1 when the freeze is malformed.
Key values are never printed; only presence is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FREEZE_PATH = REPO / "benchmarks/results/e14-v6/freeze.json"
LAUNCHER = REPO / "benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh"
MAX_CALLS = 14210
MAX_USD = 5.0
KEYED_KINDS = ("openai_compat", "deepseek")
KINDS = ("openai_compat", "deepseek", "local")
PROVIDER_ARMS = ("E-LLM", "E-adaptive")  # + formulation.scoring; C and D excluded


def digest(obj) -> str:
    return "sha256:" + hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _provider_from_env(env) -> dict | None:
    """Mirror ``orbitopt.llm_env.provider_spec`` for the fields check_provider compares."""
    model = (env.get("LLM_MODEL") or "").strip()
    kind = (env.get("LLM_KIND") or "").strip() or "openai_compat"
    if kind not in KINDS:
        raise ValueError(f"LLM_KIND={kind!r}: must be one of {list(KINDS)}")
    base_url = (env.get("LLM_BASE_URL") or "").strip()
    if not model or (kind == "openai_compat" and not base_url):
        return None
    spec = {"kind": kind, "model": model}
    if base_url:
        spec["base_url"] = base_url
    return spec


def _current_code_digest(explicit: str | None):
    if explicit:
        return explicit, "explicit --code-digest"
    try:
        sys.path.insert(0, str(REPO / "benchmarks"))
        import e14_common as C  # noqa: PLC0415
    except Exception as exc:  # numpy/scipy absent on this host
        return None, f"not computed ({type(exc).__name__})"
    return C.code_digest(), "e14_common.code_digest()"


def check(env=os.environ, freeze_path: Path = FREEZE_PATH, launcher: Path = LAUNCHER,
          code_digest: str | None = None) -> dict:
    try:
        freeze = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit(f"freeze unreadable: {freeze_path}: {exc}") from exc
    body = dict(freeze)
    claimed = body.pop("content_digest", None)
    if claimed != digest(body):
        raise SystemExit(f"{freeze_path}: content_digest does not match (seal broken)")
    protocol = freeze.get("protocol", {})
    if digest(protocol) != freeze.get("protocol_digest"):
        raise SystemExit(f"{freeze_path}: protocol_digest does not match protocol")
    frozen_provider = protocol.get("llm", {}).get("provider", {})
    gates: list[dict] = []

    def gate(name, ok, detail):
        gates.append({"name": name, "pass": bool(ok), "detail": detail})

    gate("freeze_seal", True, f"content_digest {claimed}; protocol_digest {freeze.get('protocol_digest')}")
    gate("spec_digest_recorded", bool(freeze.get("spec_digest")),
         f"spec_digest {freeze.get('spec_digest')} (recomputed by check_freeze, not here)")
    gate("frozen_provider", bool(frozen_provider),
         f"{frozen_provider.get('kind')}/{frozen_provider.get('model')} @ {frozen_provider.get('base_url')}")

    key_present = bool((env.get("LLM_API_KEY") or "").strip())
    gate("llm_api_key", key_present,
         "LLM_API_KEY set" if key_present else "LLM_API_KEY unset/empty: no provider context; "
         "DEEPSEEK_API_KEY/OPENROUTER_API_KEY/GEMINI_API_KEY are not read by the campaign")
    gate("informational_keys", True,
         {k: bool((env.get(k) or "").strip())
          for k in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "SELFHOSTED_LLM_API_KEY")})

    try:
        spec = _provider_from_env(env)
    except ValueError as exc:
        spec, provider_error = None, str(exc)
    else:
        provider_error = None
    if provider_error:
        gate("provider_is_frozen", False, provider_error)
    elif spec is None:
        gate("provider_is_frozen", False, "no LLM_* provider configured (LLM_MODEL unset)")
    else:
        have = {k: spec.get(k, "https://api.deepseek.com"
                            if k == "base_url" and spec["kind"] == "deepseek" else None)
                for k in ("kind", "model", "base_url")}
        moved = sorted(k for k, v in have.items() if v != frozen_provider.get(k))
        if spec["kind"] in KEYED_KINDS and not key_present:
            moved = sorted(set(moved) | {"api_key"})
        gate("provider_is_frozen", not moved,
             f"have {have}; frozen {frozen_provider.get('kind')}/{frozen_provider.get('model')}/"
             f"{frozen_provider.get('base_url')}; differing: {moved or 'none'}")

    current, source = _current_code_digest(code_digest)
    if current is None:
        gate("code_digest", False, f"code_digest {source}; run "
             "`bench_e14_end_to_end.py plan` on a numpy-equipped host and pass --code-digest")
    else:
        gate("code_digest", current == freeze.get("code_digest"),
             f"current {current} ({source}) vs frozen {freeze.get('code_digest')}; "
             "a moved digest means a new freeze and a full re-run (check_freeze)")

    launcher_text = Path(launcher).read_text(encoding="utf-8") if Path(launcher).exists() else ""
    gate("cost_cap_in_launcher", f"LLM_CAMPAIGN_MAX_CALLS={MAX_CALLS}" in launcher_text
         and f"LLM_CAMPAIGN_MAX_USD={MAX_USD:g}" in launcher_text,
         f"hard stop ${MAX_USD:.2f} / {MAX_CALLS} calls (user decision 2026-11-29)")
    gate("arms", True, f"provider arms {list(PROVIDER_ARMS)} + formulation.scoring; C and D excluded")

    return {"task": "R02-06", "campaign": "e14-10-campaign/6 (v6)",
            "freeze": str(freeze_path), "protocol_digest": freeze.get("protocol_digest"),
            "spec_digest": freeze.get("spec_digest"), "frozen_code_digest": freeze.get("code_digest"),
            "current_code_digest": current, "frozen_provider": frozen_provider,
            "configured_provider": spec if "spec" in locals() else None,
            "llm_api_key_present": key_present, "cost_cap": {"max_calls": MAX_CALLS, "max_usd": MAX_USD},
            "gates": gates, "ready": all(g["pass"] for g in gates)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks/results/r02-06/preflight.json")
    ap.add_argument("--code-digest", default=None,
                    help="code_digest printed by `bench_e14_end_to_end.py plan` on a numpy-equipped host")
    ap.add_argument("--freeze-path", type=Path, default=FREEZE_PATH)
    args = ap.parse_args(argv)
    report = check(freeze_path=args.freeze_path, code_digest=args.code_digest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for g in report["gates"]:
        print(f"[{'PASS' if g['pass'] else 'BLOCKED'}] {g['name']}: {g['detail']}")
    print(f"ready={report['ready']} -> {args.out}")
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
