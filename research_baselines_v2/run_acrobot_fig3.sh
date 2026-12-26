#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

PY="${PYTHON:-python}"
ROOT="results_acrobot_fig3/Acrobot-v1/ICR-RL"

mkdir -p logs_acrobot_fig3

echo "ACROBOT_FIG3_QUEUE_START $(date)"

for seed in {0..9}; do
    DIR="$ROOT/seed${seed}"
    LOG="logs_acrobot_fig3/seed${seed}.log"

    if [ ! -f "$DIR/summary.json" ]; then
        if [ -d "$DIR" ] && [ -n "$(ls -A "$DIR")" ]; then
            echo "INCOMPLETE_RESULT: $DIR"
            exit 1
        fi

        echo "RUN_START seed=$seed $(date)"

        if ! "$PY" -u train_icr_acrobot_fig3.py \
            --env Acrobot-v1 \
            --seed "$seed" > "$LOG" 2>&1; then
            echo "RUN_FAILED seed=$seed"
            tail -n 40 "$LOG"
            exit 1
        fi
    fi

    "$PY" - "$seed" <<'PY'
import csv, json, math, sys
from pathlib import Path

seed = int(sys.argv[1])
old = Path(f"results_original/Acrobot-v1/ICR-RL/seed{seed}")
new = Path(f"results_acrobot_fig3/Acrobot-v1/ICR-RL/seed{seed}")

summary = json.loads((new / "summary.json").read_text())

def read_csv(p):
    with p.open() as f:
        return list(csv.DictReader(f))

a = read_csv(old / "evals.csv")
b = read_csv(new / "evals.csv")
fig = read_csv(new / "teacher_fig3.csv")
eps = read_csv(new / "teacher_fig3_episodes.csv")

assert summary["steps"] == 10000
assert summary["training_reward"] == "original"
assert len(a) == len(b) == len(fig) == 100
assert len(eps) == 1000

for x, y, z in zip(a, b, fig):
    assert x["step"] == y["step"] == z["step"]
    for field in ("eval_mean", "eval_std"):
        assert math.isclose(
            float(x[field]), float(y[field]),
            rel_tol=0, abs_tol=1e-6
        )

    assert math.isfinite(float(z["teacher_v0"]))
    assert math.isfinite(float(z["teacher_disc"]))

print("FIG3_SEED_VALIDATED", seed)
PY

    echo "COMPLETE seed=$seed $(date)"
done

echo "ALL_ACROBOT_FIG3_RUNS_COMPLETE"
