"""Generate Figure 4: Horizon-averaged calibration diagnostics (PIT ECDF,
VaR calibration, and ES severity) for SCQF over six training seeds.

Output (dpi=300, transparent background):
- PIT_VAR_ES_calibration_seeds.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE = "#155799"
CRIMSON = "#dc143c"
BLACK = "#222222"


def main():
    df = pd.read_csv(HERE / "pit_var_es_seed_bands.csv")
    seed_cols = [c for c in df.columns if c.startswith("seed_")]

    plt.rcParams.update({
        "font.size": 9,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "text.color": "black",
        "axes.linewidth": 0.85,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.25), gridspec_kw=dict(wspace=0.28))

    # Panel 1: PIT ECDF
    ax = axes[0]
    pit = df[df["statistic"].eq("pit_ecdf")].sort_values("x")
    ax.plot(pit["x"], pit["x"], color=BLACK, ls="--", lw=1.2, zorder=2)
    for c in seed_cols:
        ax.plot(pit["x"], pit[c], color=BLUE, lw=0.55, alpha=0.35, zorder=2)
    ax.fill_between(pit["x"], pit["ci95_low"], pit["ci95_high"], color=BLUE, alpha=0.16, lw=0, zorder=1)
    ax.plot(pit["x"], pit["mean"], color=BLUE, lw=2.0, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="PIT value", ylabel="Empirical CDF")
    ax.set_title("PIT ECDF", fontsize=9.5, pad=5)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])

    # Panel 2: VaR calibration
    ax = axes[1]
    alphas = np.sort(df[df["statistic"].eq("lower_coverage")]["x"].to_numpy())
    pct_labels = ["0.2%", "0.5%", "1%", "2%", "5%"]
    ax.plot(alphas, alphas, color=BLACK, ls="--", lw=1.2, zorder=2)
    for side, mk, col in (("lower", "o", BLUE), ("upper", "s", CRIMSON)):
        sub = df[df["statistic"].eq(f"{side}_coverage")].sort_values("x")
        for c in seed_cols:
            ax.plot(sub["x"], sub[c], "-", color=col, lw=0.5, alpha=0.32, zorder=2)
        ax.fill_between(sub["x"], sub["ci95_low"], sub["ci95_high"], color=col, alpha=0.14, lw=0, zorder=1)
        ax.plot(sub["x"], sub["mean"], mk + "-", color=col, ms=4.5, lw=1.7, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(alphas)
    ax.set_xticklabels(pct_labels)
    ax.set_yticks([0.001, 0.005, 0.01, 0.05, 0.1])
    ax.set_yticklabels(["0.1%", "0.5%", "1%", "5%", "10%"])
    ax.set(xlabel=r"Nominal tail level $\alpha$", ylabel="Empirical exceedance rate")
    ax.set_title("VaR calibration", fontsize=9.5, pad=5)

    # Panel 3: ES severity
    ax = axes[2]
    ax.axhline(0, color="0.65", lw=0.7, zorder=1)
    for side, mk, col in (("lower", "o", BLUE), ("upper", "s", CRIMSON)):
        sub_r = df[df["statistic"].eq(f"{side}_realized_es")].sort_values("x")
        sub_p = df[df["statistic"].eq(f"{side}_predicted_es")].sort_values("x")
        ax.fill_between(sub_r["x"], sub_r["ci95_low"], sub_r["ci95_high"], color=col, alpha=0.15, lw=0, zorder=1)
        ax.fill_between(sub_p["x"], sub_p["ci95_low"], sub_p["ci95_high"], color=col, alpha=0.08, lw=0, zorder=1)
        ax.plot(sub_r["x"], sub_r["mean"], mk + "-", color=col, ms=4.5, lw=1.7, zorder=3)
        ax.plot(sub_p["x"], sub_p["mean"], mk + "--", color=col, ms=4.2, lw=1.35, mfc="white", mew=1.1, zorder=4)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(alphas)
    ax.set_xticklabels(pct_labels)
    ax.set(xlabel=r"Nominal tail level $\alpha$", ylabel="Tail conditional mean (bp)")
    ax.set_title("ES severity", fontsize=9.5, pad=5)

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.8, marker="o", ms=4.5),
        Line2D([0], [0], color=CRIMSON, lw=1.8, marker="s", ms=4.5),
        Line2D([0], [0], color=BLACK, lw=1.35, ls="-"),
        Line2D([0], [0], color=BLACK, lw=1.35, ls="--", marker="o", ms=4.0, mfc="white", mew=1.0),
        Line2D([0], [0], color=BLACK, lw=1.2, ls="--"),
        Patch(facecolor="0.45", alpha=0.22, edgecolor="none"),
    ]
    labels = [
        "PIT / Lower tail",
        "Upper tail",
        "Realized (solid)",
        "Forecast ES (dashed, open)",
        "Uniform / Nominal",
        "95% bootstrap CI",
    ]
    fig.legend(
        handles, labels, loc="lower center", ncol=6, frameon=False,
        bbox_to_anchor=(0.5, -0.15), columnspacing=1.1, handlelength=2.1, handletextpad=0.45, fontsize=8.3,
    )
    fig.savefig(HERE / "PIT_VAR_ES_calibration_seeds.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
