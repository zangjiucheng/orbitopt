#!/bin/bash
# E14C-09 campaign v6: run the 17 unrun provider shards on a local checkout and close the analysis.
# Decisions (user, 2026-11-29): model deepseek-flash, hard stop $5 / 14 210 calls, arms C/D excluded.
#
# usage (from the repo root, key never echoed):
#   LLM_API_KEY=... bash benchmarks/results/e14-v6/launchers/run-provider-shards-local.sh
#   (or put LLM_API_KEY=... in a mode-600 file and pass ENV_FILE=/path/to/file)
# Rerunning is safe: a written shard is skipped and cassette-held calls are replayed, never repaid.
# Run from a checkout whose code digest equals freeze.json's (`bench_e14_end_to_end.py plan` prints it), such as
# a worktree of the E14C branch tip: any later change under src/orbitopt/ makes every scored shard refuse to start.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
if [ -n "${ENV_FILE:-}" ]; then set -a; . "$ENV_FILE"; set +a; fi
[ -n "${LLM_API_KEY:-}" ] || { echo "LLM_API_KEY empty: refusing to run" >&2; exit 5; }
export LLM_KIND=deepseek LLM_MODEL=deepseek-flash LLM_BASE_URL=https://api.deepseek.com
export LLM_CAMPAIGN_MAX_CALLS=14210 LLM_CAMPAIGN_MAX_USD=5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONPATH=src
PY="${E14_PY:-python}"
OUT=benchmarks/results/e14-v6
BENCH=benchmarks/bench_e14_end_to_end.py

SHARDS=()
for arm in E-LLM E-adaptive; do
  for fam in ackley bi_objective constrained_quadratic integration knapsack linear_program rastrigin rosenbrock; do
    SHARDS+=("cells.scoring.$arm.$fam")
  done
done
SHARDS+=(formulation.scoring)

for s in "${SHARDS[@]}"; do
  echo "== $s"
  set +e
  "$PY" "$BENCH" run --out "$OUT" --shard "$s" --max-llm-usd 5 --max-llm-calls 14210
  rc=$?
  set -e
  if [ $rc -ne 0 ]; then echo "shard $s stopped rc $rc (3 = hard stop); rerun to resume" >&2; exit $rc; fi
done

"$PY" "$BENCH" reconcile --out "$OUT"
"$PY" "$BENCH" collect --out "$OUT"
"$PY" "$BENCH" verify --out "$OUT"
"$PY" "$BENCH" analyze --out "$OUT"
"$PY" "$BENCH" report --out "$OUT"
"$PY" benchmarks/e14_stats_v4.py analyze "$OUT/cells.csv"
echo "done: commit $OUT (tables.md, statistics-v4.*, analysis.json, cells.csv, manifest.json, shards/) and the report"
