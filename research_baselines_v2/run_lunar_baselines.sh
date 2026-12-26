#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PY="${PYTHON:-python}"
TRAINER="train_policy_lunarlander.py"
ROOT="results_lunarlander/LunarLander-v3"

mkdir -p logs_lunarlander

test -f "$TRAINER" || {
    echo "ERROR: LunarLander trainer not found"
    exit 1
}

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "START LunarLander Baselines"
echo "Date: $(date)"
echo "Methods: PPO, TRPO"
echo "Seeds: 0-9"
echo "Budget: 100000 steps/run"

for method in PPO TRPO; do
    for seed in {0..9}; do

        DIR="$ROOT/$method/seed$seed"
        LOG="logs_lunarlander/${method}_seed${seed}.log"

        if [ -f "$DIR/summary.json" ]; then
            # Validate a completed result before skipping it.
            if "$PY" - "$DIR" "$method" "$seed" <<'PY'
import csv, json, sys
from pathlib import Path

p = Path(sys.argv[1])
method = sys.argv[2]
seed = int(sys.argv[3])

s = json.loads((p / "summary.json").read_text())
with (p / "evals.csv").open() as f:
    rows = list(csv.DictReader(f))

assert s["method"] == method
assert s["seed"] == seed
assert s["steps"] == 100000
assert s["training_reward"] == "original"
assert s["evaluation_reward"] == "original"
assert len(rows) == 100
assert [int(r["step"]) for r in rows] == list(
    range(1000, 100001, 1000)
)
PY
            then
                echo "SKIP VALID: $method seed$seed"
                continue
            fi

            echo "ERROR: Existing result failed validation: $DIR"
            exit 1
        fi

        if [ -d "$DIR" ] && [ -n "$(ls -A "$DIR")" ]; then
            echo "ERROR: Incomplete result exists: $DIR"
            exit 1
        fi

        echo "======================================"
        echo "RUN_START method=$method seed=$seed"
        echo "Date: $(date)"
        echo "======================================"

        if ! "$PY" -u "$TRAINER" \
            --env LunarLander-v3 \
            --method "$method" \
            --seed "$seed" \
            > "$LOG" 2>&1; then

            echo "FAILED: $method seed$seed"
            tail -n 40 "$LOG"
            exit 1
        fi

        echo "COMPLETE: $method seed$seed"
        tail -n 1 "$LOG"
    done
done

echo "ALL_LUNAR_BASELINES_COMPLETE"
echo "Date: $(date)"
