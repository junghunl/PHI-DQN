#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PY="${PYTHON:-python}"

mkdir -p logs_acrobot_qdiag

echo "ACRO_QDIAG_QUEUE_REGISTERED $(date)"

# Wait for the existing LunarLander ICR-RL tmux to finish.
while tmux has-session -t '=icr_lunarlander' 2>/dev/null; do
    echo "WAITING_FOR_LUNARLANDER $(date)"
    sleep 60
done

# Do not start if LunarLander failed or stopped early.
grep -Fxq \
  'ALL_ICR_LUNARLANDER_RUNS_COMPLETE' \
  logs_lunarlander/icr_queue.log || {
    echo "ERROR: LunarLander queue did not finish successfully"
    exit 1
}

"$PY" - <<'PY'
import json
from pathlib import Path

root = Path("results_lunarlander/LunarLander-v3/ICR-RL")

for seed in range(10):
    p = root / f"seed{seed}/summary.json"
    assert p.exists(), p

    s = json.loads(p.read_text())
    assert s["env"] == "LunarLander-v3"
    assert s["seed"] == seed
    assert s["steps"] == 100000

print("LUNARLANDER_10_SEEDS_VERIFIED")
PY

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

echo "ACRO_QDIAG_TRAINING_START $(date)"

for seed in {0..9}; do
    DIR="results_acrobot_qdiag/Acrobot-v1/ICR-RL/seed${seed}"
    LOG="logs_acrobot_qdiag/seed${seed}.log"

    if [ -f "$DIR/summary.json" ]; then
        echo "SKIP_EXISTING seed=$seed"
        continue
    fi

    if [ -d "$DIR" ] && [ -n "$(ls -A "$DIR")" ]; then
        echo "ERROR: Incomplete result: $DIR"
        exit 1
    fi

    echo "RUN_START seed=$seed $(date)"

    if ! "$PY" -u train_icr_acrobot_qdiag.py \
        --env Acrobot-v1 \
        --seed "$seed" > "$LOG" 2>&1; then
        echo "FAILED seed=$seed"
        tail -n 40 "$LOG"
        exit 1
    fi

    "$PY" - "$DIR" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = json.loads((p / "summary.json").read_text())

with (p / "evals.csv").open() as f:
    ev = list(csv.DictReader(f))

with (p / "teacher_q.csv").open() as f:
    q = list(csv.DictReader(f))

assert s["steps"] == 10000
assert s["training_reward"] == "original"
assert s["evaluation_reward"] == "original"
assert len(ev) == 100
assert [int(r["step"]) for r in ev] == list(
    range(100, 10001, 100)
)
assert len(q) == 3200

assert all(
    math.isfinite(float(r["eval_mean"]))
    for r in ev
)

print("SEED_VALIDATED", s["seed"], "Q_ROWS", len(q))
PY

    echo "COMPLETE seed=$seed $(date)"
done

echo "ALL_ACRO_QDIAG_RUNS_COMPLETE"
