import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results")
OUT = Path("figures_main_baselines")
OUT.mkdir(exist_ok=True)

ENVS = [
    ("Acrobot-v1", 10000, 100, (-505, 0)),
    ("CartPole-v1", 50000, 500, (0, 505)),
    ("MountainCar-v0", 50000, 500, (-205, -90)),
]

COLORS = {
    "PPO": "#1f77b4",
    "TRPO": "#ff7f0e",
    "ICR-RL": "#2ca02c",
}

METHODS = ("PPO", "TRPO", "ICR-RL")

fig, axes = plt.subplots(
    1, 3, figsize=(16, 4.8)
)

for i, (env, budget, interval, ylim) in enumerate(ENVS):
    ax = axes[i]
    steps_ref = np.arange(
        interval, budget + 1, interval
    )

    for method in METHODS:
        curves = []

        for seed in range(10):
            path = (
                ROOT / env / method /
                f"seed{seed}" / "evals.csv"
            )

            assert path.exists(), path

            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))

            steps = np.array(
                [int(r["step"]) for r in rows]
            )
            values = np.array(
                [float(r["eval_mean"]) for r in rows]
            )

            assert np.array_equal(
                steps, steps_ref
            ), f"Step mismatch: {path}"
            assert np.all(np.isfinite(values)), path

            curves.append(values)

        data = np.stack(curves)
        assert data.shape == (10, 100)

        mean = data.mean(axis=0)
        sd = data.std(axis=0, ddof=1)

        ax.plot(
            steps_ref, mean,
            color=COLORS[method],
            linewidth=2,
            label=method,
            zorder=3
        )

        ax.fill_between(
            steps_ref,
            mean - sd,
            mean + sd,
            color=COLORS[method],
            alpha=0.10,
            linewidth=0,
            zorder=2
        )

        print(
            f"{env} {method}: "
            f"final={mean[-1]:.2f}, "
            f"SD={sd[-1]:.2f}"
        )

    letter = "abc"[i]
    ax.set_title(
        f"({letter}) {env}",
        fontsize=13,
        fontweight="semibold"
    )

    ax.set_xlabel("Training Environment Steps")
    ax.set_ylabel(
        "Evaluation Return (Original Reward)"
    )
    ax.set_xlim(0, budget)
    ax.set_ylim(*ylim)

    ax.grid(alpha=0.16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(labelsize=9)
    ax.ticklabel_format(
        axis="x", style="plain"
    )

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles, labels,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=3,
    frameon=False,
    fontsize=11
)

fig.subplots_adjust(
    left=0.055,
    right=0.99,
    top=0.88,
    bottom=0.23,
    wspace=0.32
)

png = OUT / "Combined_Baselines_Paper.png"
pdf = OUT / "Combined_Baselines_Paper.pdf"

fig.savefig(png, dpi=300)
fig.savefig(pdf)
plt.close(fig)

print("SAVED:", png)
print("SAVED:", pdf)
print("COMBINED_FIGURE_COMPLETE")
