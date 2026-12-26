from pathlib import Path
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "research_baselines_v2/results_acrobot_qdiag/Acrobot-v1/probe_states.npy"
# Generate fixed probes without touching any training process.
if not PROBE.exists():
    import numpy as np

    sys.path.insert(0, str(ROOT / "research_team_reference"))
    from tabrl.config import load_config
    from tabrl.envs import make_env

    cfg = load_config([
        str(ROOT / "research_team_reference/conf/envs/icr_acrobot.yaml")
    ])
    cfg.env.reward = "original"

    env = make_env(cfg.env)
    rng = np.random.default_rng(20261204)

    states = []
    for i in range(32):
        obs, _ = env.reset(seed=8100000 + i)

        for _ in range(7 * i):
            action = int(rng.integers(env.action_space.n))
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

        states.append(np.asarray(obs, dtype=np.float32))

    env.close()

    states = np.stack(states)
    assert states.shape == (32, 6)
    assert np.isfinite(states).all()

    PROBE.parent.mkdir(parents=True, exist_ok=True)
    np.save(PROBE, states)

    PROBE.with_suffix(".json").write_text(json.dumps({
        "environment": "Acrobot-v1",
        "reward": "original",
        "count": 32,
        "reset_seed_for_probe_i": "8100000 + i",
        "action_rng_seed": 20261204,
        "random_action_steps_for_probe_i": "7 * i",
        "representation": "environment observations",
    }, indent=2))

    print("FIXED_PROBES_CREATED")

