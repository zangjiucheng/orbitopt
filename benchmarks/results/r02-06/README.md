# R02-06 — LLM Campaign v6: real-provider run attempt (negative result)

Task #621, epic #615. Experiment only; no feature code and no change under
`src/orbitopt/` (features belong to E29). `benchmarks/results/e14-v6/` is
untouched.

## Decision: the "TBD" items are already decided by the freeze

| item | value | authority |
|---|---|---|
| Campaign | `e14-10-campaign/6` (campaign v6), protocol digest `sha256:d7012b8d…`, spec digest `sha256:e5104c34…` | `benchmarks/results/e14-v6/freeze.json` |
| Provider / model | `deepseek` / `deepseek-flash` @ `https://api.deepseek.com`, temperature 0, thinking disabled | freeze `protocol.llm.provider`; enforced by `check_provider` in `benchmarks/e14_common.py` |
| Cost cap | **$5.00 hard stop, 14 210 calls** (campaign-wide ledger, worst-case reservation before every network call) | user decision 2026-11-29, recorded in `benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh` |
| Arms | `E-LLM` + `E-adaptive` (16 scoring cell shards) + `formulation.scoring`; **C and D excluded** | same launcher / decision |
| Per-cell caps | C/D/E-LLM call caps as frozen (E-adaptive under arm E's cap), 200 000 tokens, reservation-refused before the call | freeze `protocol.llm.per_cell`, `benchmarks/e14_llm.py` |
| Analysis | statistical protocol v4 (`benchmarks/e14_stats_v4.py analyze`), one statistic per declared sample set | `docs/benchmarks/e14c08_statistical_protocol_v4.md` |

Substitutes are not equivalent: the self-hosted `muse-glimmer-1.5-30b`
endpoint answers (with `SELFHOSTED_LLM_API_KEY`) but `check_provider` refuses
it (kind/model/base URL differ) and `e14_llm` has no pinned price for it, so
the ledger hard stop cannot estimate spend. OpenRouter/Gemini/DeepSeek keys
in the container are empty, and the campaign reads only the `LLM_*`
variables (`src/orbitopt/llm_env.py`) — `DEEPSEEK_API_KEY` is not a
substitute for `LLM_API_KEY`.

## Required API key

Exactly one, supplied out of band, never committed:

```sh
# mode-600 file or environment; the key is never echoed
export LLM_API_KEY='...'          # DeepSeek API key
export LLM_KIND=deepseek LLM_MODEL=deepseek-flash LLM_BASE_URL=https://api.deepseek.com
```

The launcher sets the last three itself and requires `LLM_API_KEY`.

## What was attempted, and what blocked it

`benchmarks/r02_06_preflight.py` (stdlib-only, makes no model call) was run
locally and on the compute host; its retained output is
[`preflight.json`](preflight.json) (compute host, with the code digest from
`bench_e14_end_to_end.py plan`). Two independent gates block the run:

1. **No key.** `LLM_API_KEY` unset/empty on both hosts (also
   `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` empty; no
   `~/.llm_env`). `context_from_env` therefore returns no provider.
2. **Code digest moved.** Current `sha256:c4f08ab8…` vs frozen
   `sha256:84a68c8b…` (spec and protocol digests still match). `check_freeze`
   refuses every scoring shard. A refreeze means a full re-run of the
   rule arms, not just the provider shards — and still needs the key.

Direct evidence, compute host: `bench_e14_end_to_end.py run --shard
cells.scoring.E-LLM.ackley` raised
`FreezeError: frozen digests moved since the freeze: ['code_digest']` before
any call — no shard written, no `llm_ledger.jsonl` created.

Result: **provider arms remain `not_run`, $0.00 spent, no calls recorded
because none were made.** This negative result is retained here instead of
faking a run with a mock or a non-frozen model.

## How to run when the blockers clear

From a checkout whose `plan` code digest equals the freeze's (or after a
deliberate refreeze + full re-run, with a new freeze file — never edit the
existing one):

```sh
python3 benchmarks/r02_06_preflight.py --code-digest <from plan>   # must print ready=True
LLM_API_KEY=... bash benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh
```

The launcher runs the 17 provider shards under the $5 / 14 210-call stop,
then `reconcile → collect → verify → analyze → report → e14_stats_v4.py
analyze`. Rerunning is safe: written shards are skipped and cassette-held
calls are replayed from `benchmarks/results/e14-v6/runs/`, never repaid.
