import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "research_team_reference"
ICR = ROOT / "ICR_Figure2_Server_Kit_v2/matched"
sys.path.insert(0, str(TEAM))
sys.path.insert(0, str(ICR))

from agent import ICRAgent
from tabrl.config import load_config
from tabrl.envs import evaluate, make_env

FILES = {
    "CartPole-v1": "icr_cartpole.yaml",
    "MountainCar-v0": "icr_mountaincar.yaml",
    "Acrobot-v1": "icr_acrobot.yaml",
}
COMMIT = "7c8c3c49b0fae7251a658941eb56af640d5cd206"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=FILES, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()

    assert 0 <= a.seed <= 9
    assert a.env == "Acrobot-v1"

    cfg = load_config([str(TEAM / "conf/envs" / FILES[a.env])])
    cfg.seed = a.seed
    cfg.env.reward = "original"

    checkpoint = Path.home() / ".cache/tabpfn/tabpfn-v2-regressor.ckpt"
    assert checkpoint.exists(), checkpoint

    assert cfg.env.reward == "original"
    assert cfg.train.eval_episodes == 10
    assert cfg.train.total_steps == cfg.train.eval_every * 100

    import core

    if a.check_only:
        print("ICR PREFLIGHT PASSED")
        print("Environment:", a.env)
        print("Budget:", cfg.train.total_steps)
        print("Evaluation interval:", cfg.train.eval_every)
        print("Checkpoint:", checkpoint)
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES")

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    args = SimpleNamespace(
        budget=1024,
        iterations=10,
        ensemble=8,
        device="cuda",
        checkpoint=checkpoint,
    )

    env = make_env(cfg.env)
    assert cfg.env.reward == "original"

    agent = ICRAgent(
        int(np.prod(env.observation_space.shape)),
        env.action_space.n,
        args
    )

    out = ROOT / "research_baselines_v2/results_acrobot_qdiag" / a.env / "ICR-RL" / f"seed{a.seed}"
    if out.exists() and any(out.iterdir()):
        raise RuntimeError("Already completed: " + str(out))
    out.mkdir(parents=True, exist_ok=True)

    probe_states = np.load(
        ROOT / "research_baselines_v2/results_acrobot_qdiag/Acrobot-v1/probe_states.npy"
    )
    assert probe_states.ndim == 2
    assert probe_states.shape[1] == int(np.prod(env.observation_space.shape))
    assert agent.n_actions == 3
    assert np.isfinite(probe_states).all()

    probe_fit_count = None
    probe_q_cache = None

    evaluations = []
    eval_cache = None
    eval_cache_fit_count = None
    global_step = 0
    episode = 0
    started = time.monotonic()

    with (out / "evals.csv").open("w", newline="") as ef, \
         (out / "episodes.csv").open("w", newline="") as pf, \
         (out / "teacher_q.csv").open("w", newline="") as qf:

        ew = csv.writer(ef)
        pw = csv.writer(pf)
        qw = csv.writer(qf)
        qw.writerow(
            ["step", "probe_id", "fit_count", "has_model"]
            + [f"q{j}" for j in range(agent.n_actions)]
        )
        ew.writerow(["step", "eval_mean", "eval_std", "wall_time_s", "cache_hit"])
        pw.writerow([
            "episode", "step", "length", "training_return",
            "original_return", "epsilon", "accepted", "partial"
        ])

        print(
            f"RUN_START env={a.env} method=ICR-RL "
            f"seed={a.seed} budget={cfg.train.total_steps}",
            flush=True
        )

        while global_step < cfg.train.total_steps:
            episode += 1
            obs, _ = env.reset(seed=a.seed * 100_000 + episode)

            eps = core.epsilon(a.env, episode)
            trajectory = []
            training_total = 0.0
            original_total = 0.0
            length = 0
            done = False
            accepted = False

            agent.q_min = np.inf
            agent.q_max = -np.inf

            while not done and global_step < cfg.train.total_steps:
                action = agent.act(obs, eps)
                next_obs, r, term, trunc, info = env.step(action)
                done = bool(term or trunc)
                assert np.isclose(
                    float(r), float(info["raw_reward"])
                ), "Training reward is not original!"


                trajectory.append((
                    obs, action, float(r), next_obs, float(term)
                ))
                training_total += float(r)
                original_total += float(info["raw_reward"])
                obs = next_obs
                length += 1
                global_step += 1

                if done:
                    accepted = agent.update(trajectory, training_total)

                if global_step % cfg.train.eval_every == 0:
                    def q_fn(states):
                        states = np.asarray(states, dtype=np.float32)
                        n = len(states)
                        na = agent.n_actions
                        if agent.model is None:
                            return np.zeros((n, na), dtype=np.float32)

                        s = np.repeat(states, na, axis=0)
                        actions = np.tile(np.arange(na), n)
                        features = agent.features(s, actions)
                        return np.asarray(
                            agent.model.predict(features)
                        ).reshape(n, na)

                    cache_hit = (
                        eval_cache is not None
                        and eval_cache_fit_count == agent.fit_count
                    )

                    if not cache_hit:
                        returns, _, _ = evaluate(
                            cfg.env, q_fn, 10, 9_000_000, cfg.gamma
                        )
                        eval_cache = np.asarray(
                            returns, dtype=np.float64
                        ).copy()
                        eval_cache_fit_count = agent.fit_count

                    returns = eval_cache
                    mean = float(np.mean(returns))
                    std = float(np.std(returns))
                    evaluations.append((global_step, mean))

                    ew.writerow([
                        global_step, mean, std,
                        round(time.monotonic() - started, 2),
                        int(cache_hit)
                    ])
                    ef.flush()

                    if agent.model is None:
                        qvals = None
                    elif (
                        probe_q_cache is not None
                        and probe_fit_count == agent.fit_count
                    ):
                        qvals = probe_q_cache
                    else:
                        py_rng = random.getstate()
                        np_rng = np.random.get_state()
                        torch_rng = torch.get_rng_state()
                        cuda_rng = torch.cuda.get_rng_state_all()

                        try:
                            qvals = np.asarray(
                                q_fn(probe_states),
                                dtype=np.float64,
                            )
                        finally:
                            random.setstate(py_rng)
                            np.random.set_state(np_rng)
                            torch.set_rng_state(torch_rng)
                            torch.cuda.set_rng_state_all(cuda_rng)

                        assert qvals.shape == (
                            len(probe_states), agent.n_actions
                        )
                        assert np.isfinite(qvals).all(), (
                            "Non-finite teacher Q-values"
                        )

                        probe_q_cache = qvals.copy()
                        probe_fit_count = agent.fit_count

                    for probe_id in range(len(probe_states)):
                        if qvals is None:
                            values = [""] * agent.n_actions
                        else:
                            values = [
                                repr(float(v))
                                for v in qvals[probe_id]
                            ]

                        qw.writerow([
                            global_step,
                            probe_id,
                            agent.fit_count,
                            int(qvals is not None),
                            *values,
                        ])

                    qf.flush()
                    print(
                        f"EVAL step={global_step} "
                        f"mean={mean:.3f} std={std:.3f}",
                        flush=True
                    )

            # Only complete episodes enter ICR-RL's context/FQI.
            # A partially collected final episode is not fitted.
            partial = not done
            # Complete episodes were updated on their final step.
            # Partial episodes are never fitted.

            pw.writerow([
                episode, global_step, length,
                training_total, original_total,
                eps, int(accepted), int(partial)
            ])
            pf.flush()

    env.close()

    assert len(evaluations) == 100
    assert evaluations[-1][0] == cfg.train.total_steps

    summary = {
        "env": a.env,
        "method": "ICR-RL",
        "seed": a.seed,
        "steps": global_step,
        "episodes": episode,
        "eval_episodes": 10,
        "eval_seed_start": 9_000_000,
        "training_reward": "original",
        "evaluation_reward": "original",
        "final_eval": evaluations[-1][1],
        "auc_eval": float(np.mean([v for _, v in evaluations])),
        "accepted_episodes": len(agent.hist),
        "fit_count": agent.fit_count,
        "wall_time_s": round(time.monotonic() - started, 2),
        "reference_commit": COMMIT,
        "evaluation_timing": "after_episode_end_update_if_done",
        "diagnostic": "ICR_FQI_regressor_all_action_Q_on_fixed_probes",
        "probe_count": len(probe_states),
        "probe_seed": 8100000,
        "q_recording": "after_eval_same_checkpoint",
        "q_file": "teacher_q.csv",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("RUN_COMPLETE", json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
