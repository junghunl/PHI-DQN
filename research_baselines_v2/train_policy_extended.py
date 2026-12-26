import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import TRPO

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "research_team_reference"
sys.path.insert(0, str(REPO))

from tabrl.config import load_config
from tabrl.envs import make_env, evaluate

ENV_FILES = {
    "CartPole-v1": "icr_cartpole.yaml",
    "MountainCar-v0": "icr_mountaincar.yaml",
    "Acrobot-v1": "icr_acrobot.yaml",
}

class SeededEpisodes(gym.Wrapper):
    """Match the research trainer's per-episode reset seeds."""

    def __init__(self, env, train_seed):
        super().__init__(env)
        self.train_seed = int(train_seed)
        self.episode = 0

    def reset(self, **kwargs):
        self.episode += 1
        kwargs["seed"] = self.train_seed * 100_000 + self.episode
        return self.env.reset(**kwargs)


class ResearchEval(BaseCallback):
    def __init__(self, cfg, output):
        super().__init__(verbose=0)
        self.cfg = cfg
        self.output = Path(output)
        self.records = []
        self.started = time.monotonic()

    def _on_training_start(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.csv_file = (self.output / "evals.csv").open(
            "w", newline=""
        )
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(
            ["step", "eval_mean", "eval_std", "wall_time_s"]
        )
        self.csv_file.flush()

    def _on_step(self):
        steps = self.num_timesteps
        budget = self.cfg.train.total_steps

        if steps % self.cfg.train.eval_every == 0:
            n_actions = self.training_env.action_space.n

            def policy_as_q(obs_batch):
                actions, _ = self.model.predict(
                    obs_batch, deterministic=True
                )
                actions = np.asarray(actions).reshape(-1)
                q = np.zeros(
                    (len(actions), n_actions),
                    dtype=np.float32
                )
                q[np.arange(len(actions)), actions.astype(int)] = 1.0
                return q

            returns, _, _ = evaluate(
                self.cfg.env,
                policy_as_q,
                self.cfg.train.eval_episodes,
                9_000_000,
                self.cfg.gamma,
            )

            row = [
                steps,
                float(np.mean(returns)),
                float(np.std(returns)),
                round(time.monotonic() - self.started, 2),
            ]
            self.records.append(row)
            self.writer.writerow(row)
            self.csv_file.flush()

            print(
                f"EVAL step={steps} "
                f"mean={row[1]:.3f} "
                f"std={row[2]:.3f}",
                flush=True,
            )

        if steps % 10_000 == 0:
            self.model.save(
                str(self.output / f"model_step_{steps}")
            )
            print(
                f"CHECKPOINT_SAVED step={steps}",
                flush=True
            )

        # Never collect interactions beyond the stated budget.
        return steps < budget

    def _on_training_end(self):
        self.csv_file.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env", required=True, choices=["Acrobot-v1"]
    )
    parser.add_argument(
        "--method", required=True, choices=["PPO", "TRPO"]
    )
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    assert 0 <= args.seed <= 9

    cfg = load_config([
        str(REPO / "conf/envs" / ENV_FILES[args.env])
    ])
    cfg.seed = args.seed
    cfg.device = "cpu"

    cfg.train.total_steps = 50_000
    cfg.train.eval_every = 500

    assert cfg.env.id == args.env
    assert cfg.env.reward == "icr_rl"
    assert cfg.train.eval_episodes == 10
    assert (
        cfg.train.total_steps // cfg.train.eval_every == 100
    )

    output = (
        ROOT / "research_baselines_v2/results_extended"
        / args.env / args.method / f"seed{args.seed}"
    )

    if (output / "summary.json").exists():
        raise RuntimeError(
            f"Completed result already exists: {output}"
        )

    output.mkdir(parents=True, exist_ok=True)

    env = SeededEpisodes(
        make_env(cfg.env), args.seed
    )
    env.action_space.seed(args.seed)

    common = dict(
        policy="MlpPolicy",
        env=env,
        seed=args.seed,
        device="cpu",
        verbose=0,
        policy_kwargs={"net_arch": [64, 64]},
    )

    if args.method == "PPO":
        model = PPO(
            **common,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=cfg.gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            vf_coef=1.0,
        )
    else:
        model = TRPO(
            **common,
            learning_rate=1e-3,
            n_steps=512,
            batch_size=512,
            n_critic_updates=20,
            gamma=cfg.gamma,
            gae_lambda=0.98,
            target_kl=0.01,
            cg_max_steps=15,
            cg_damping=0.001,
        )

    callback = ResearchEval(cfg, output)

    print(
        f"RUN_START env={args.env} "
        f"method={args.method} seed={args.seed} "
        f"budget={cfg.train.total_steps}",
        flush=True,
    )

    model.learn(
        total_timesteps=cfg.train.total_steps,
        callback=callback,
        progress_bar=False,
    )

    assert model.num_timesteps == cfg.train.total_steps
    assert len(callback.records) == 100
    assert callback.records[-1][0] == cfg.train.total_steps

    checkpoint_steps = [
        10000, 20000, 30000, 40000, 50000
    ]

    for step in checkpoint_steps:
        assert (
            output / f"model_step_{step}.zip"
        ).exists(), f"Missing checkpoint {step}"

    means = [row[1] for row in callback.records]

    summary = {
        "env": args.env,
        "method": args.method,
        "seed": args.seed,
        "steps": model.num_timesteps,
        "eval_episodes": cfg.train.eval_episodes,
        "eval_seed_start": 9_000_000,
        "training_reward": cfg.env.reward,
        "evaluation_reward": "original",
        "final_eval": means[-1],
        "auc_eval": float(np.mean(means)),
        "wall_time_s": round(
            time.monotonic() - callback.started, 2
        ),
        "reference_commit":
            "7c8c3c49b0fae7251a658941eb56af640d5cd206",
        "evaluation_timing": "step_callback",
        "evaluation_interval_steps": 500,
        "training_schedule_horizon_steps": 50000,
        "model_checkpoint_steps": checkpoint_steps,
        "rollout_stop_behavior":
            "callback_stop_at_exact_budget",
    }

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    model.save(str(output / "model"))
    env.close()

    print("RUN_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
