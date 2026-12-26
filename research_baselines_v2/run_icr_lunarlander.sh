#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PY="${PYTHON:-python}"
ROOT="results_lunarlander/LunarLander-v3/ICR-RL"

mkdir -p logs_lunarlander

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "ICR-RL LUNARLANDER QUEUE START $(date)"

for seed in {0..9}; do
    DIR="$ROOT/seed$seed"
    LOG="logs_lunarlander/ICR-RL_seed${seed}.log"

    if [ -f "$DIR/summary.json" ]; then
        "$PY" - "$DIR" "$seed" <<'PY'
import csv, json, sys
from pathlib import Path

p = Path(sys.argv[1])
seed = int(sys.argv[2])
s = json.loads((p / "summary.json").read_text())
with (p / "evals.csv").open() as f:
    rows = list(csv.DictReader(f))

assert s["env"] == "LunarLander-v3"
assert s["method"] == "ICR-RL"
assert s["seed"] == seed
assert s["steps"] == 100000
assert s["training_reward"] == "original"
assert s["evaluation_reward"] == "original"
assert s["experiment_variant"] == "icr_rl_lunarlander_extension"
assert len(rows) == 100
assert [int(r["step"]) for r in rows] == list(
    range(1000, 100001, 1000)
)
PY
        echo "SKIP VALID seed=$seed"
        continue
    fi

    if [ -d "$DIR" ] && [ -n "$(ls -A "$DIR")" ]; then
        echo "ERROR: Incomplete result $DIR"
        exit 1
    fi

    echo "RUN_START seed=$seed $(date)"

    if ! "$PY" -u train_icr_lunarlander.py \
        --env LunarLander-v3 \
        --seed "$seed" \
        > "$LOG" 2>&1; then
        echo "FAILED seed=$seed"
        tail -n 40 "$LOG"
        exit 1
    fi

    echo "COMPLETE seed=$seed $(date)"
    tail -n 1 "$LOG"
done

echo "ALL_ICR_LUNARLANDER_RUNS_COMPLETE"
