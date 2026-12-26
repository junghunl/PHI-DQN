import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results")
OUT = Path("figures_main_baselines")
OUT.mkdir(parents=True, exist_ok=True)

ENVS = {
    "CartPole-v1": {
        "budget": 50_000,
        "interval": 500,
        "min_return": 0,
        "max_return": 500,
    },
    "MountainCar-v0": {
        "budget": 50_000,
        "interval": 500,
        "min_return": -200,
        "max_return": 0,
    },
}

COLORS = {
    "PPO": "#1f77b4",
    "TRPO": "#ff7f0e",
    "ICR-RL": "#2ca02c",
}

for env, settings in ENVS.items():
    fig, ax = plt.subplots(figsize=(9, 5.2))

    expected_steps = np.arange(
        settings["interval"],
        settings["budget"] + 1,
        settings["interval"]
    )

    for method in ("PPO", "TRPO", "ICR-RL"):
        curves = []

        for seed in range(10):
            path = (
                ROOT / env / method
                / f"seed{seed}" / "evals.csv"
            )

            assert path.exists(), path

            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))

            steps = np.array(
                [int(r["step"]) for r in rows]
            )
            returns = np.array(
                [float(r["eval_mean"]) for r in rows]
            )

            assert np.array_equal(
                steps, expected_steps
            ), f"Checkpoint mismatch: {path}"

            assert np.all(np.isfinite(returns)), path

            curves.append(returns)

        arr = np.stack(curves)

        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)

        lower = np.clip(
            mean - sd,
            settings["min_return"],
            settings["max_return"]
        )
        upper = np.clip(
            mean + sd,
            settings["min_return"],
            settings["max_return"]
        )

        ax.plot(
            expected_steps,
            mean,
            color=COLORS[method],
            linewidth=2.3,
            label=method,
        )

        ax.fill_between(
            expected_steps,
            lower,
            upper,
            color=COLORS[method],
            alpha=0.12,
            linewidth=0,
        )

        print(
            f"{env} {method}: "
            f"10 seeds, final mean={mean[-1]:.2f}",
            flush=True
        )

    ax.set_title(f"{env} | 10 Seeds", fontsize=15)
    ax.set_xlabel("Training Environment Steps")
    ax.set_ylabel("Evaluation Return (Original Reward)")

    ax.set_xlim(0, settings["budget"])
    ax.set_ylim(
        settings["min_return"] -
        (10 if env == "CartPole-v1" else 5),
        settings["max_return"]
    )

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

    png = OUT / f"{env}_paper.png"
    pdf = OUT / f"{env}_paper.pdf"

    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print("SAVED:", png)
    print("SAVED:", pdf)

print("ALL_PAPER_FIGURES_COMPLETE")
