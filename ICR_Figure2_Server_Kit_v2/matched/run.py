"""Independent audit runner. One run per directory; completion marker written last."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import TRPO

from core import ENVS, METHODS, epsilon, finite, reward
from agent import ICRAgent

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text())

def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()

class Shaped(gym.Wrapper):
    def __init__(self, env, name):
        super().__init__(env)
        self.name = name

    def step(self, action):
        obs, raw, term, trunc, info = self.env.step(action)
        shaped = float(reward(self.name, obs))
        info["measure"] = (float(raw), shaped, bool(term), bool(trunc))
        return obs, shaped, term, trunc, info

class Logger:
    def __init__(self, stream):
        self.writer = csv.DictWriter(stream, fieldnames="episode steps cumulative_steps raw_return shaped_return terminated truncated train_calls_before_action epsilon accepted context_size gate_before q_min q_max target_min target_max".split())
        self.writer.writeheader()
        self.stream = stream
        self.episode = self.total = 0
        self.reset()

    def reset(self):
        self.steps = 0
        self.raw = self.shaped = 0.

    def step(self, info):
        raw, shaped, self.term, self.trunc = info["measure"]
        finite([raw, shaped], "step rewards")
        self.total += 1
        self.steps += 1
        self.raw += raw
        self.shaped += shaped

    def finish(self, **extra):
        self.episode += 1
        self.writer.writerow(dict(episode=self.episode, steps=self.steps, cumulative_steps=self.total,
                                  raw_return=self.raw, shaped_return=self.shaped, terminated=int(self.term),
                                  truncated=int(self.trunc), **extra))
        self.stream.flush()
        self.reset()

class StopEpisodes(BaseCallback):
    def __init__(self, log, episodes):
        super().__init__()
        self.log = log
        self.episodes = episodes

    def _on_step(self):
        self.log.step(self.locals["infos"][0])
        if self.locals["dones"][0]:
            self.log.finish(train_calls_before_action=self.model.train_calls)
        return self.log.episode < self.episodes

def baseline(args, env, log):
    cls = {"DQN": DQN, "PPO": PPO, "TRPO": TRPO}[args.method]
    class Counted(cls):
        train_calls = 0
        def train(self, *a, **kw):
            result = super().train(*a, **kw)
            self.train_calls += 1
            for key, value in self.logger.name_to_value.items():
                if key.startswith("train/") and np.isscalar(value) and isinstance(value, (int,float,np.number)):
                    finite(value, key)
            return result

    model = Counted("MlpPolicy", env, seed=args.seed, device="cpu", **CFG[args.method])
    horizon = 250 * 501
    model.learn(total_timesteps=horizon, callback=StopEpisodes(log, args.episodes))
    for name, p in model.policy.named_parameters():
        if not torch.isfinite(p).all():
            raise FloatingPointError(name)
    return {"train_calls": model.train_calls, "sb3_n_updates": model._n_updates,
            "schedule_horizon_steps": horizon, "policy": str(model.policy)}

def icr(args, env, log):
    args.budget = CFG["budget"]
    args.iterations = 10
    args.ensemble = CFG["n_estimators"]
    agent = ICRAgent(int(np.prod(env.observation_space.shape)),env.action_space.n,args)
    for ep in range(1,args.episodes+1):
        obs,_ = env.reset(seed=args.seed if ep==1 else None)
        trajectory = []
        eps = epsilon(args.env,ep)
        agent.q_min,agent.q_max = np.inf,-np.inf
        while True:
            act = agent.act(obs,eps)
            ns,r,term,trunc,info = env.step(act)
            trajectory.append((obs,act,r,ns,float(term)))
            log.step(info)
            obs = ns
            if term or trunc:
                break
        threshold = np.quantile(list(agent.hist.values()),.95) if agent.hist else ""
        accepted = agent.update(trajectory,log.shaped)
        log.finish(epsilon=eps,accepted=int(accepted),context_size=len(agent.s),
                   gate_before=threshold,q_min=agent.q_min if np.isfinite(agent.q_min) else "",
                   q_max=agent.q_max if np.isfinite(agent.q_max) else "",
                   target_min=agent.target_min if accepted else "",target_max=agent.target_max if accepted else "")
    return {"context_returns":list(agent.hist.values()),"accepted_episodes":len(agent.hist),
            "fit_count":agent.fit_count}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env",choices=ENVS,required=True)
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--episodes",type=int,default=250,choices=range(1,251),metavar="1..250")
    p.add_argument("--cap",type=int,help="diagnostic TimeLimit override")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--root",type=Path,required=True)
    args = p.parse_args()
    if args.method=="ICR-RL" and (not args.checkpoint or not args.checkpoint.is_file()):
        p.error("Supply the actual checkpoint path")
    if args.cap is not None and args.cap < 1:
        p.error("cap must be positive")
    if args.method=="ICR-RL" and digest(args.checkpoint)!="2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736":
        p.error("Checkpoint differs from the declared v2 regressor")
    if args.method=="ICR-RL" and args.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    opts = {} if args.cap is None else {"max_episode_steps":args.cap}
    env = Shaped(gym.make(args.env, **opts),args.env)
    env.action_space.seed(args.seed)
    specs = {"versions":{n:version(n) for n in ("gymnasium","numpy","stable-baselines3","sb3-contrib","torch","tabpfn","scikit-learn")},
             "python":platform.python_version(), "files":{n:digest(HERE/n) for n in ("core.py","run.py","agent.py","config.json")},
             "episodes":args.episodes, "cap":args.cap,"effective_limit":env.spec.max_episode_steps,
             "device":args.device if args.method=="ICR-RL" else "cpu", "env":args.env,"method":args.method,"seed":args.seed,
             "checkpoint":digest(args.checkpoint) if args.method=="ICR-RL" else None}
    target = args.root/args.env/f"seed{args.seed}"/args.method
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        record = json.loads((target/"run.json").read_text())
        if record["specs"]!=specs or digest(target/"episodes.csv")!=record["csv_sha256"]:
            raise ValueError(f"Existing run differs or is corrupt: {target}")
        print("Already complete",target)
        return
    work=Path(tempfile.mkdtemp(prefix=f".{target.name}-",dir=target.parent))
    try:
        with (work/"episodes.csv").open("w",newline="") as f, (work/"warnings.log").open("w") as warn, warnings.catch_warnings():
            warnings.simplefilter("always",RuntimeWarning)
            locations = set()
            def record_warning(message, category, filename, lineno, file=None, line=None):
                warn.write(f"episode={log.episode+1} step={log.total} {filename}:{lineno} {category.__name__}: {message}\n")
                key = (filename, lineno, str(message))
                if key not in locations and issubclass(category, RuntimeWarning):
                    import traceback
                    warn.writelines(traceback.format_stack(limit=18))
                    locations.add(key)
                warn.flush()
            log=Logger(f)
            warnings.showwarning=record_warning
            info=icr(args,env,log) if args.method=="ICR-RL" else baseline(args,env,log)
        if log.episode!=args.episodes:
            raise RuntimeError(f"Recorded only {log.episode} episodes")
        (work/"run.json").write_text(json.dumps({"specs":specs,"info":info,"csv_sha256":digest(work/"episodes.csv")},indent=2))
        os.rename(work,target)
        print("Complete",target,log.total,info.get("train_calls"))
    finally:
        env.close()
if __name__=="__main__":
    main()
