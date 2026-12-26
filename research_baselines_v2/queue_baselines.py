import sys
import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = Path(sys.executable)
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)

ENVIRONMENTS = (
    "Acrobot-v1",
    "CartPole-v1",
    "MountainCar-v0",
)
BUDGETS = {
    "Acrobot-v1": 10000,
    "CartPole-v1": 50000,
    "MountainCar-v0": 50000,
}

parser = argparse.ArgumentParser()
parser.add_argument("--group", choices=["icr", "cpu"], required=True)
args = parser.parse_args()

def report(*items):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *items, flush=True)

def result_dir(env, method, seed):
    return RESULTS / env / method / f"seed{seed}"

def valid_result(env, method, seed):
    path = result_dir(env, method, seed)
    summary_file = path / "summary.json"
    evaluation_file = path / "evals.csv"

    if not summary_file.exists():
        return False

    with summary_file.open() as f:
        summary = json.load(f)

    with evaluation_file.open() as f:
        rows = list(csv.DictReader(f))

    expected = BUDGETS[env]
    steps = [int(r["step"]) for r in rows]

    assert summary["env"] == env
    assert summary["method"] == method
    assert summary["seed"] == seed
    assert summary["steps"] == expected
    assert len(steps) == 100
    assert steps == list(range(expected // 100, expected + 1, expected // 100))
    assert summary["eval_episodes"] == 10
    assert summary["evaluation_reward"] == "original"
    assert summary["reference_commit"] == (
        "7c8c3c49b0fae7251a658941eb56af640d5cd206"
    )

    if method in ("PPO", "TRPO"):
        assert (path / "model.zip").exists()

    return True

def tmux_exists(session):
    return subprocess.run(
        ["tmux", "has-session", "-t", session],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0

def run_one(env, method, seed):
    directory = result_dir(env, method, seed)

    if valid_result(env, method, seed):
        report("SKIP_VALID", env, method, seed)
        return

    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(
            f"Incomplete existing result; refusing to overwrite: {directory}"
        )

    if method == "ICR-RL":
        command = [
            str(PYTHON), "-u", str(ROOT / "train_icr_baseline.py"),
            "--env", env, "--seed", str(seed),
        ]
    else:
        command = [
            str(PYTHON), "-u", str(ROOT / "train_policy_baseline.py"),
            "--env", env, "--method", method,
            "--seed", str(seed),
        ]

    env_vars = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        env_vars[name] = "1"

    env_vars["CUDA_VISIBLE_DEVICES"] = (
        os.environ.get("CUDA_VISIBLE_DEVICES", "0") if method == "ICR-RL" else ""
    )

    log = LOGS / f"{method}_{env}_seed{seed}.log"

    report("RUN_START", env, method, seed)

    with log.open("w") as output:
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=env_vars,
            stdout=output,
            stderr=subprocess.STDOUT,
        )

    if result.returncode != 0:
        raise RuntimeError(
            f"Run failed ({result.returncode}); inspect {log}"
        )

    if not valid_result(env, method, seed):
        raise RuntimeError(f"Invalid result: {directory}")

    report("RUN_VERIFIED", env, method, seed)

def main():
    if args.group == "icr":
        report("WAITING_FOR_EXISTING_ICR_SEED0")

        while tmux_exists("research_icr_cached"):
            time.sleep(60)

        # Never start a second GPU run unless the existing one
        # completed successfully.
        if not valid_result("Acrobot-v1", "ICR-RL", 0):
            raise RuntimeError(
                "Existing Acrobot ICR-RL seed0 did not complete "
                "successfully. GPU queue stopped."
            )

        report("EXISTING_ICR_SEED0_VERIFIED")

        for env in ENVIRONMENTS:
            for seed in range(10):
                run_one(env, "ICR-RL", seed)

    else:
        for env in ENVIRONMENTS:
            for method in ("PPO", "TRPO"):
                for seed in range(10):
                    run_one(env, method, seed)

    report("ALL_RUNS_COMPLETE", args.group)

try:
    main()
except Exception as exc:
    report("QUEUE_FAILED", repr(exc))
    raise
