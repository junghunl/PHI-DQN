import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from sb3_contrib import TRPO

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "research_baselines_v2"
TEAM = ROOT / "research_team_reference"
sys.path.insert(0, str(TEAM))

from tabrl.config import load_config
from tabrl.envs import evaluate

CONFIGS = {
    "Acrobot-v1": "icr_acrobot.yaml",
    "CartPole-v1": "icr_cartpole.yaml",
    "MountainCar-v0": "icr_mountaincar.yaml",
}
METHODS = {"PPO": PPO, "TRPO": TRPO}
TOL = 1e-5

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode", choices=["smoke", "all"], required=True
)
args = parser.parse_args()

def jobs():
    result = []

    # Main shaped-reward baselines
    for env in CONFIGS:
        for method in METHODS:
            for seed in range(10):
                result.append(
                    ("main", env, method, seed)
                )

    # Acrobot original-reward ablation
    for method in METHODS:
        for seed in range(10):
            result.append(
                ("original", "Acrobot-v1", method, seed)
            )

    # Acrobot 50k extended experiment
    for method in METHODS:
        for seed in range(10):
            result.append(
                ("extended", "Acrobot-v1", method, seed)
            )

    return result

def validate(group, env, method, seed):
    folder = {
        "main": "results",
        "original": "results_original",
        "extended": "results_extended",
    }[group]

    path = PROJECT / folder / env / method / f"seed{seed}"

    summary = json.loads(
        (path / "summary.json").read_text()
    )

    assert summary["env"] == env
    assert summary["method"] == method
    assert summary["seed"] == seed
    assert summary["evaluation_reward"] == "original"
    assert summary["eval_episodes"] == 10
    assert summary["eval_seed_start"] == 9000000

    config_name = (
        "acrobot.yaml"
        if group == "original"
        else CONFIGS[env]
    )

    cfg = load_config([
        str(TEAM / "conf/envs" / config_name)
    ])

    model_path = path / "model.zip"
    assert model_path.exists(), model_path

    model = METHODS[method].load(
        str(model_path), device="cpu"
    )

    n_actions = model.action_space.n

    def policy_as_q(obs_batch):
        actions, _ = model.predict(
            obs_batch, deterministic=True
        )
        actions = np.asarray(actions).reshape(-1)

        q = np.zeros(
            (len(actions), n_actions),
            dtype=np.float32
        )
        q[
            np.arange(len(actions)),
            actions.astype(int)
        ] = 1.0

        return q

    returns, _, _ = evaluate(
        cfg.env,
        policy_as_q,
        10,
        9_000_000,
        cfg.gamma,
    )

    reproduced = float(np.mean(returns))

    with (path / "evals.csv").open() as f:
        rows = list(csv.DictReader(f))

    recorded = float(rows[-1]["eval_mean"])
    summary_final = float(summary["final_eval"])

    assert abs(recorded - summary_final) < TOL, (
        "CSV/summary mismatch"
    )

    delta = reproduced - recorded
    status = (
        "MATCH" if abs(delta) < TOL
        else "MISMATCH"
    )

    return [
        group, env, method, seed,
        recorded, reproduced, delta, status
    ]

all_jobs = jobs()

if args.mode == "smoke":
    selected = [
        ("main", "Acrobot-v1", "PPO", 0),
        ("original", "Acrobot-v1", "PPO", 0),
        ("extended", "Acrobot-v1", "TRPO", 0),
    ]
else:
    selected = all_jobs

output = PROJECT / "validation"
output.mkdir(exist_ok=True)

filename = (
    "saved_policy_smoke.csv"
    if args.mode == "smoke"
    else "saved_policy_validation.csv"
)

matches = mismatches = errors = 0

with (output / filename).open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "group", "env", "method", "seed",
        "recorded_final", "reproduced_final",
        "delta", "status"
    ])

    for group, env, method, seed in selected:
        try:
            result = validate(
                group, env, method, seed
            )
            writer.writerow(result)
            status = result[-1]

            if status == "MATCH":
                matches += 1
            else:
                mismatches += 1

            print(
                group, env, method, seed,
                status,
                f"delta={result[6]:+.6f}",
                flush=True
            )

        except Exception as exc:
            errors += 1
            writer.writerow([
                group, env, method, seed,
                "", "", "", "ERROR"
            ])
            print(
                "VALIDATION_ERROR",
                group, env, method, seed,
                repr(exc), flush=True
            )

        f.flush()

print(
    "VALIDATION_COMPLETE",
    f"MATCH={matches}",
    f"MISMATCH={mismatches}",
    f"ERROR={errors}",
    flush=True
)
