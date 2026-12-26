import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results/Acrobot-v1")
OUT = Path("figures_main_baselines")

colors = {
    "PPO": "#1f77b4",
    "TRPO": "#ff7f0e",
    "ICR-RL": "#2ca02c",
}

fig, ax = plt.subplots(figsize=(9, 5.2))

for method in ["PPO", "TRPO", "ICR-RL"]:
    curves = []

    for seed in range(10):
        path = ROOT / method / f"seed{seed}/evals.csv"

        with path.open() as f:
            rows = list(csv.DictReader(f))

        steps = np.array(
            [int(r["step"]) for r in rows]
        )
        returns = np.array(
            [float(r["eval_mean"]) for r in rows]
        )

        assert len(steps) == 100

        curves.append(returns)

    arr = np.stack(curves)

    mean = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=1)

    lower = np.clip(mean - sd, -500, 0)
    upper = np.clip(mean + sd, -500, 0)

    ax.plot(
        steps, mean,
        color=colors[method],
        linewidth=2.3,
        label=method,
    )

    ax.fill_between(
        steps, lower, upper,
        color=colors[method],
        alpha=0.12,
        linewidth=0,
    )

ax.set_title("Acrobot-v1 | 10 Seeds", fontsize=15)
ax.set_xlabel("Training Environment Steps")
ax.set_ylabel("Evaluation Return (Original Reward)")
ax.set_ylim(-510, 0)
ax.set_xlim(0, 10000)

ax.grid(alpha=0.18)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    ncol=3,
    frameon=False,
)

fig.tight_layout()

png = OUT / "Acrobot-v1_paper.png"
pdf = OUT / "Acrobot-v1_paper.pdf"

fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")

plt.close(fig)

print("SAVED:", png)
print("SAVED:", pdf)
