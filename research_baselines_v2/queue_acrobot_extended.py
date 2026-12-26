import sys

import csv
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = Path(sys.executable)
RESULTS = ROOT / "results_extended" / "Acrobot-v1"
LOGS = ROOT / "logs" / "acrobot_extended"
LOGS.mkdir(parents=True, exist_ok=True)

CHECKPOINTS = [10000, 20000, 30000, 40000, 50000]
COMMIT = "7c8c3c49b0fae7251a658941eb56af640d5cd206"

def report(*items):
    print(time.strftime("%Y-%m-%d %H:%M:%S"),
          *items, flush=True)

def valid(method, seed):
    path = RESULTS / method / f"seed{seed}"
    summary_file = path / "summary.json"

    if not summary_file.exists():
        return False

    d = json.loads(summary_file.read_text())

    assert d["env"] == "Acrobot-v1"
    assert d["method"] == method
    assert d["seed"] == seed
    assert d["steps"] == 50000
    assert d["training_reward"] == "icr_rl"
    assert d["evaluation_reward"] == "original"
    assert d["eval_episodes"] == 10
    assert d["eval_seed_start"] == 9000000
    assert d["reference_commit"] == COMMIT
    assert d["evaluation_interval_steps"] == 500
    assert d["model_checkpoint_steps"] == CHECKPOINTS

    with (path / "evals.csv").open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 100
    assert [int(r["step"]) for r in rows] == list(
        range(500, 50001, 500)
    )

    assert (path / "model.zip").exists()

    for step in CHECKPOINTS:
        assert (
            path / f"model_step_{step}.zip"
        ).exists()

    return True

def run(method, seed):
    path = RESULTS / method / f"seed{seed}"

    if valid(method, seed):
        report("SKIP_VALID", method, seed)
        return

    if path.exists() and any(path.iterdir()):
        raise RuntimeError(
            f"Incomplete result; refusing overwrite: {path}"
        )

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"
    ):
        env[name] = "1"

    cmd = [
        str(PYTHON), "-u",
        str(ROOT / "train_policy_extended.py"),
        "--env", "Acrobot-v1",
        "--method", method,
        "--seed", str(seed)
    ]

    log = LOGS / f"{method}_seed{seed}.log"

    report("RUN_START", method, seed)

    with log.open("w") as f:
        result = subprocess.run(
            cmd, cwd=ROOT, env=env,
            stdout=f, stderr=subprocess.STDOUT
        )

    if result.returncode:
        raise RuntimeError(
            f"Training failed: {log}"
        )

    if not valid(method, seed):
        raise RuntimeError(f"Invalid result: {path}")

    report("RUN_VERIFIED", method, seed)

try:
    for method in ("PPO", "TRPO"):
        for seed in range(10):
            run(method, seed)

    report("ALL_RUNS_COMPLETE extended")

except Exception as exc:
    report("QUEUE_FAILED", repr(exc))
    raise
