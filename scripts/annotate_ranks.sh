#!/usr/bin/env bash
set -uo pipefail

n=${1:?usage: [SCRIPT=experiments/ingest.py] [GPUS=0,0,1] [LOG_DIR=dir] scripts/annotate_ranks.sh <ranks> -- <script overrides>}
shift
[ "${1:-}" = "--" ] && shift
root=$(cd "$(dirname "$0")/.." && pwd)
logs=${LOG_DIR:-$root/logs/annotate/$(date +%Y-%m-%d_%H-%M-%S)}
IFS=, read -ra gpus <<< "${GPUS:-}"
mkdir -p "$logs"

pids=()
trap 'kill "${pids[@]}" 2>/dev/null' INT TERM
for ((r = 0; r < n; r++)); do
  vars=(RANK=$r WORLD_SIZE=$n)
  [ ${#gpus[@]} -gt 0 ] && vars+=(CUDA_VISIBLE_DEVICES=${gpus[r % ${#gpus[@]}]})
  env "${vars[@]}" python "$root/${SCRIPT:-experiments/annotate.py}" "$@" hydra.run.dir="$logs/rank$r" > "$logs/rank$r.log" 2>&1 &
  pids+=($!)
  echo "rank $r: pid $! ${vars[*]} log $logs/rank$r.log"
done

status=0
for r in "${!pids[@]}"; do
  if wait "${pids[r]}"; then echo "rank $r: ok"; else echo "rank $r: failed (exit $?), see $logs/rank$r.log"; status=1; fi
done

out=$(printf '%s\n' "$@" | sed -n 's/^out_dir=//p' | tail -1)
if [ -n "$out" ]; then
  for f in "$out"/events-*.jsonl "$out"/part-*.jsonl; do
    [ -f "$f" ] && echo "$(wc -l < "$f") records in $f"
  done
fi
exit $status
