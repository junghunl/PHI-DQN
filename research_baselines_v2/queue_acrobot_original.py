import sys
import csv
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = Path(sys.executable)

RESULTS = ROOT / "results_original" / "Acrobot-v1"
LOGS = ROOT / "logs" / "acrobot_original"
LOGS.mkdir(parents=True, exist_ok=True)

COMMIT = "7c8c3c49b0fae7251a658941eb56af640d5cd206"


def report(*parts):
    print(time.strftime("%Y-%m-%d %H:%M:%S"),
          *parts, flush=True)


def valid(method, seed):
    path = RESULTS / method / f"seed{seed}"

    summary_path = path / "summary.json"
    csv_path = path / "evals.csv"
    model_path = path / "model.zip"

    if not summary_path.exists():
        return False

    assert csv_path.exists(), csv_path
    assert model_path.exists(), model_path

    summary = json.loads(summary_path.read_text())

    assert summary["env"] == "Acrobot-v1"
    assert summary["method"] == method
    assert summary["seed"] == seed
    assert summary["steps"] == 10000
    assert summary["training_reward"] == "original"
    assert summary["evaluation_reward"] == "original"
    assert summary["eval_episodes"] == 10
    assert summary["eval_seed_start"] == 9000000
    assert summary["reference_commit"] == COMMIT

    with csv_path.open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 100
    assert [int(r["step"]) for r in rows] == list(
        range(100, 10001, 100)
    )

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

    cmd = [
        str(PYTHON), "-u",
        str(ROOT / "train_policy_original.py"),
        "--env", "Acrobot-v1",
        "--method", method,
        "--seed", str(seed),
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""

    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[name] = "1"

    log = LOGS / f"{method}_seed{seed}.log"

    report("RUN_START", method, seed)

    with log.open("w") as f:
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"{method} seed {seed} failed: {log}"
        )

    if not valid(method, seed):
        raise RuntimeError(
            f"Result validation failed: {path}"
        )

    report("RUN_VERIFIED", method, seed)


try:
    for method in ("PPO", "TRPO"):
        for seed in range(10):
            run(method, seed)

    report("ALL_RUNS_COMPLETE original")

except Exception as exc:
    report("QUEUE_FAILED", repr(exc))
    raise
