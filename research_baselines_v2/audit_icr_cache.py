import bisect
import csv
import json
from pathlib import Path

ROOT = Path("results")
REPORT = Path("validation/icr_cache_audit.csv")
REPORT.parent.mkdir(parents=True, exist_ok=True)

ENVS = {
    "Acrobot-v1": (10000, 100),
    "CartPole-v1": (50000, 500),
    "MountainCar-v0": (50000, 500),
}

def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def audit(env, seed, budget, interval):
    path = ROOT / env / "ICR-RL" / f"seed{seed}"

    if not (path / "summary.json").exists():
        return None

    summary = json.loads(
        (path / "summary.json").read_text()
    )
    evals = read_csv(path / "evals.csv")
    episodes = read_csv(path / "episodes.csv")

    errors = []
    checks = 0
    hits = 0
    misses = 0

    expected_steps = list(
        range(interval, budget + 1, interval)
    )
    actual_steps = [int(r["step"]) for r in evals]

    if actual_steps != expected_steps:
        errors.append("CHECKPOINT_SEQUENCE_INVALID")

    if len(evals) != 100:
        errors.append("CHECKPOINT_COUNT_INVALID")

    if summary["steps"] != budget:
        errors.append("BUDGET_MISMATCH")

    if summary["eval_episodes"] != 10:
        errors.append("EVALUATION_EPISODES_MISMATCH")

    if summary["evaluation_reward"] != "original":
        errors.append("EVALUATION_REWARD_MISMATCH")

    accepted_steps = sorted(
        int(r["step"])
        for r in episodes
        if int(r["accepted"]) == 1
    )

    if len(accepted_steps) != summary["accepted_episodes"]:
        errors.append("ACCEPTED_EPISODE_COUNT_MISMATCH")

    if summary["fit_count"] != 11 * len(accepted_steps):
        errors.append("FQI_FIT_COUNT_MISMATCH")

    last_real_eval = None
    previous_step = 0

    for r in evals:
        step = int(r["step"])
        mean = float(r["eval_mean"])
        std = float(r["eval_std"])

        if "cache_hit" not in r:
            errors.append(f"MISSING_CACHE_FIELD step={step}")
            break

        hit = int(r["cache_hit"])

        left = bisect.bisect_right(
            accepted_steps, previous_step
        )
        right = bisect.bisect_right(
            accepted_steps, step
        )
        model_updated = right > left

        # A real evaluation is required at the first
        # checkpoint and after any accepted trajectory.
        expected_hit = (
            last_real_eval is not None
            and not model_updated
        )

        if hit not in (0, 1):
            errors.append(f"INVALID_CACHE_FLAG step={step}")

        elif bool(hit) != expected_hit:
            errors.append(
                f"CACHE_INVALIDATION_ERROR step={step}"
            )

        if hit == 1:
            hits += 1

            if last_real_eval is None:
                errors.append(
                    f"CACHE_WITHOUT_SOURCE step={step}"
                )
            elif (mean, std) != last_real_eval:
                errors.append(
                    f"CACHED_VALUE_MISMATCH step={step}"
                )

        else:
            misses += 1
            last_real_eval = (mean, std)

        previous_step = step
        checks += 1

    return {
        "env": env,
        "seed": seed,
        "checkpoints": checks,
        "cache_hits": hits,
        "real_evaluations": misses,
        "accepted_episodes": len(accepted_steps),
        "status": "PASS" if not errors else "FAIL",
        "errors": ";".join(errors),
    }

results = []

for env, (budget, interval) in ENVS.items():
    for seed in range(10):
        result = audit(env, seed, budget, interval)
        if result is not None:
            results.append(result)

fields = [
    "env", "seed", "checkpoints",
    "cache_hits", "real_evaluations",
    "accepted_episodes", "status", "errors"
]

with REPORT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

for r in results:
    print(
        f"{r['env']:15s} seed={r['seed']} "
        f"checkpoints={r['checkpoints']:3d} "
        f"cache_hits={r['cache_hits']:3d} "
        f"accepted={r['accepted_episodes']:3d} "
        f"{r['status']}"
    )
    if r["errors"]:
        print("  ERRORS:", r["errors"])

passed = sum(r["status"] == "PASS" for r in results)
failed = sum(r["status"] == "FAIL" for r in results)

print()
print(
    "CACHE_AUDIT_COMPLETE",
    f"RUNS={len(results)}",
    f"PASS={passed}",
    f"FAIL={failed}"
)
print("REPORT:", REPORT)

if failed:
    raise SystemExit(1)
