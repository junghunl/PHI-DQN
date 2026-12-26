import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("results")
OUT = Path("figures_main_baselines")
OUT.mkdir(exist_ok=True)

ENVS = ["Acrobot-v1", "CartPole-v1", "MountainCar-v0"]
METHODS = ["PPO", "TRPO", "ICR-RL"]

ENV_LABELS = {
    "Acrobot-v1": "Acrobot-v1",
    "CartPole-v1": "CartPole-v1",
    "MountainCar-v0": "MountainCar-v0",
}

def load_eval_curves(env, method):
    curves = []
    steps_ref = None

    method_dir = ROOT / env / method
    if not method_dir.exists():
        return None, []

    for seed_dir in sorted(method_dir.glob("seed*")):
        eval_path = seed_dir / "evals.csv"
        if not eval_path.exists():
            continue

        with eval_path.open() as f:
            rows = list(csv.DictReader(f))

        if not rows:
            continue

        steps = np.array([int(r["step"]) for r in rows], dtype=float)
        means = np.array([float(r["eval_mean"]) for r in rows], dtype=float)

        if steps_ref is None:
            steps_ref = steps
        else:
            if len(steps) != len(steps_ref) or not np.allclose(steps, steps_ref):
                print(f"[WARN] step mismatch: {env} {method} {seed_dir.name}")
                continue

        curves.append(means)

    return steps_ref, curves


def load_summary_stats(env, method):
    vals_auc = []
    vals_final = []

    method_dir = ROOT / env / method
    if not method_dir.exists():
        return None

    for seed_dir in sorted(method_dir.glob("seed*")):
        p = seed_dir / "summary.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        vals_auc.append(float(d["auc_eval"]))
        vals_final.append(float(d["final_eval"]))

    if not vals_auc:
        return None

    return {
        "n": len(vals_auc),
        "auc_mean": float(np.mean(vals_auc)),
        "auc_std": float(np.std(vals_auc, ddof=1)) if len(vals_auc) > 1 else 0.0,
        "final_mean": float(np.mean(vals_final)),
        "final_std": float(np.std(vals_final, ddof=1)) if len(vals_final) > 1 else 0.0,
    }


# -------------------------------------------------
# 1) Environment-wise learning curves
# -------------------------------------------------
for env in ENVS:
    plt.figure(figsize=(8, 5))

    any_data = False

    for method in METHODS:
        steps, curves = load_eval_curves(env, method)
        if steps is None or len(curves) == 0:
            continue

        any_data = True
        arr = np.vstack(curves)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
        se = std  # Use Standard Deviation across seeds

        label = f"{method} (n={arr.shape[0]})"
        plt.plot(steps, mean, label=label)
        plt.fill_between(steps, mean - se, mean + se, alpha=0.2)

        print(
            f"{env:15s} {method:7s} "
            f"Final={mean[-1]:8.2f} "
            f"Seeds={arr.shape[0]}"
        )

    if not any_data:
        plt.close()
        continue

    plt.title(f"{ENV_LABELS[env]}: Mean ± SD Learning Curve")
    plt.xlabel("Training Steps")
    plt.ylabel("Evaluation Return (original reward)")
    plt.legend(loc="best", frameon=False)
    plt.tight_layout()

    out_path = OUT / f"{env}_learning_curve.png"
    plt.savefig(out_path, dpi=200)
    plt.close()
    print("SAVED:", out_path)


# -------------------------------------------------
# 2) Combined summary bar charts
# -------------------------------------------------
summary = {env: {} for env in ENVS}
for env in ENVS:
    for method in METHODS:
        stats = load_summary_stats(env, method)
        if stats is not None:
            summary[env][method] = stats

# AUC chart
x = np.arange(len(ENVS))
width = 0.24

plt.figure(figsize=(10, 5))
offsets = [-width, 0, width]

for i, method in enumerate(METHODS):
    means = []
    errs = []
    for env in ENVS:
        s = summary[env].get(method)
        if s is None:
            means.append(np.nan)
            errs.append(0.0)
        else:
            means.append(s["auc_mean"])
            errs.append(s["auc_std"])
    plt.bar(x + offsets[i], means, width=width, yerr=errs, capsize=4, label=method)

plt.xticks(x, [ENV_LABELS[e] for e in ENVS])
plt.ylabel("AUC of evaluation return")
plt.title("Baseline Comparison: AUC")
plt.legend()
plt.tight_layout()
auc_path = OUT / "baseline_auc_summary.png"
plt.savefig(auc_path, dpi=200)
plt.close()
print("SAVED:", auc_path)

# Final chart
plt.figure(figsize=(10, 5))
for i, method in enumerate(METHODS):
    means = []
    errs = []
    for env in ENVS:
        s = summary[env].get(method)
        if s is None:
            means.append(np.nan)
            errs.append(0.0)
        else:
            means.append(s["final_mean"])
            errs.append(s["final_std"])
    plt.bar(x + offsets[i], means, width=width, yerr=errs, capsize=4, label=method)

plt.xticks(x, [ENV_LABELS[e] for e in ENVS])
plt.ylabel("Final evaluation return")
plt.title("Baseline Comparison: Final Return")
plt.legend()
plt.tight_layout()
final_path = OUT / "baseline_final_summary.png"
plt.savefig(final_path, dpi=200)
plt.close()
print("SAVED:", final_path)

# -------------------------------------------------
# 3) Save a compact CSV summary too
# -------------------------------------------------
csv_path = OUT / "baseline_summary_table.csv"
with csv_path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["env", "method", "n", "auc_mean", "auc_std", "final_mean", "final_std"])
    for env in ENVS:
        for method in METHODS:
            s = summary[env].get(method)
            if s is None:
                continue
            w.writerow([
                env, method, s["n"],
                round(s["auc_mean"], 6),
                round(s["auc_std"], 6),
                round(s["final_mean"], 6),
                round(s["final_std"], 6),
            ])

print("SAVED:", csv_path)
print("ALL_DONE")
