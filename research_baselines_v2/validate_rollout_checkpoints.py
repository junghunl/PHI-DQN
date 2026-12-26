import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from sb3_contrib import TRPO

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "research_baselines_v2"
TEAM = BASE / "research_team_reference"
sys.path.insert(0, str(TEAM))

from tabrl.config import load_config
from tabrl.envs import evaluate

CONFIG = TEAM / "conf/envs/icr_acrobot.yaml"
OUTPUT = ROOT / "validation"
OUTPUT.mkdir(exist_ok=True)

METHODS = {"PPO": PPO, "TRPO": TRPO}
ROLLOUT_LENGTHS = {"PPO": 2048, "TRPO": 512}
CHECKPOINTS = [10000, 20000, 30000, 40000, 50000]
TOL = 1e-5

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode", choices=["smoke", "all"], required=True
)
args = parser.parse_args()

cfg = load_config([str(CONFIG)])

assert cfg.env.id == "Acrobot-v1"
assert cfg.env.reward == "icr_rl"

def validate(method, seed, step):
    path = (
        ROOT / "results_extended/Acrobot-v1"
        / method / f"seed{seed}"
    )

    with (path / "evals.csv").open() as f:
        rows = list(csv.DictReader(f))

    matching = [
        r for r in rows if int(r["step"]) == step
    ]
    assert len(matching) == 1

    recorded = float(matching[0]["eval_mean"])

    model_path = path / f"model_step_{step}.zip"
    assert model_path.exists(), model_path

    model = METHODS[method].load(
        str(model_path), device="cpu"
    )

    assert model.num_timesteps == step, (
        method, seed, step, model.num_timesteps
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
    delta = reproduced - recorded

    rollout = ROLLOUT_LENGTHS[method]
    remaining = step % rollout

    status = (
        "MATCH" if abs(delta) <= TOL
        else "MISMATCH"
    )

    return [
        method, seed, step,
        rollout, remaining,
        recorded, reproduced, delta, status
    ]

if args.mode == "smoke":
    jobs = [
        ("PPO", 0, 10000),
        ("TRPO", 0, 10000),
        ("PPO", 0, 50000),
    ]
else:
    jobs = [
        (method, seed, step)
        for method in METHODS
        for seed in range(10)
        for step in CHECKPOINTS
    ]

filename = (
    "rollout_checkpoint_smoke.csv"
    if args.mode == "smoke"
    else "rollout_checkpoint_validation.csv"
)

matches = 0
mismatches = 0
errors = 0

with (OUTPUT / filename).open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "method", "seed", "step",
        "rollout_length", "step_mod_rollout",
        "recorded_mean", "reproduced_mean",
        "delta", "status"
    ])

    for method, seed, step in jobs:
        try:
            row = validate(method, seed, step)
            writer.writerow(row)

            if row[-1] == "MATCH":
                matches += 1
            else:
                mismatches += 1

            print(
                method,
                f"seed={seed}",
                f"step={step}",
                row[-1],
                f"delta={row[-2]:+.6f}",
                f"rollout_offset={row[4]}",
                flush=True
            )

        except Exception as exc:
            errors += 1
            writer.writerow([
                method, seed, step,
                "", "", "", "", "", "ERROR"
            ])
            print(
                "VALIDATION_ERROR",
                method, seed, step,
                repr(exc), flush=True
            )

        f.flush()

print(
    "CHECKPOINT_VALIDATION_COMPLETE",
    f"MATCH={matches}",
    f"MISMATCH={mismatches}",
    f"ERROR={errors}",
    flush=True
)

if mismatches or errors:
    raise SystemExit(1)
