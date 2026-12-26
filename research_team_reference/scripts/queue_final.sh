#!/bin/bash
# Final experiments paper sweep (conf/sweeps/final.yaml), seeds 0-9 seed-major, resumable; a 2nd pass retries failures.
#   setsid nohup scripts/queue_final.sh > results/queue_final.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
mkdir -p results
echo "START $(date -u '+%F %T') UTC"
for pass in 1 2; do
  "$P" tools/sweep.py conf/sweeps/final.yaml --workers ${WORKERS:-4}
  echo "PASS_DONE $pass $(date -u '+%F %T') UTC"
done
echo "QUEUE_DONE $(date -u '+%F %T') UTC"
