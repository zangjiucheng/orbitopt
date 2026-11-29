#!/bin/bash
# usage: e14jobs-v6.sh <code-dir> <out-dir> <label> <max-usd> <extra run args> <shard> [<shard> ...]
# Runs the still-unrun provider shards of campaign v6 one at a time (arm E-LLM / E-adaptive cells, then the
# formulation suite). Rerunning is safe: a written shard is skipped, and every call a cassette holds is served
# from it, so an interrupted run resumes without repeating a paid call. Exit 3 (hard stop), 4 (STOP marker)
# or 5 (no key) ends the job.
CODE="$1"; OUT="$2"; LABEL="$3"; USD="$4"; EXTRA="$5"; shift 5
ROOT="${E14_V6_ROOT:-$HOME/e14-10-campaign-v6}"
mkdir -p "$ROOT/logs"
for SHARD in "$@"; do
  for attempt in 1 2 3; do
    # shellcheck disable=SC2086
    "$(dirname "$0")/e14run-v6.sh" "$CODE" "$OUT" "$LABEL" run --shard "$SHARD" $EXTRA \
      --max-llm-usd "$USD" --max-llm-calls 14210
    rc=$?
    [ $rc -eq 0 ] && break
    if [ $rc -eq 3 ] || [ $rc -eq 4 ] || [ $rc -eq 5 ]; then
      echo "jobs stopped rc $rc shard $SHARD $(date -u +%FT%TZ)" >> "$ROOT/logs/$LABEL.log"; exit $rc
    fi
    echo "retry shard $SHARD after rc $rc (attempt $attempt) $(date -u +%FT%TZ)" >> "$ROOT/logs/$LABEL.log"
    sleep 30
  done
done
echo "jobs done $(date -u +%FT%TZ)" >> "$ROOT/logs/$LABEL.log"
