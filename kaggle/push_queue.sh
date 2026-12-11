#!/usr/bin/env bash
# Push queued private Kaggle kernels one by one when a GPU slot frees (limit: 2 concurrent batch GPU sessions).
cd /workspace/rsi-alignment-drift
for d in "$@"; do
  while true; do
    out=$(kaggle kernels push -p kaggle/$d 2>&1 | tail -1)
    echo "$(date '+%F %T') $d: $out"
    if echo "$out" | grep -q "successfully pushed"; then break; fi
    sleep 120
  done
done
echo "$(date '+%F %T') queue empty"
