"""Generate Figure 5: Economic value V(r) of early warnings across cost-loss ratios,
for 2024 cross-validation and 2025-2026 holdout, with user cost-loss weights overlaid
on a secondary right axis.

Output (dpi=300, transparent background):
- warning_decision_curves.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
SERIES = {
    "SCQF": ("SCQF", "#155799", "-", 2.1),
    "TimeXer": ("TimeXer", "#dc143c", "-", 1.45),
    "Kumo": ("Kumo", "#6250d6", "-", 1.45),
    "GARCH-t": ("GARCH-$t$", "#222222", (0, (4, 2)), 1.35),
}


def main():
    s = pd.read_csv(HERE / "value_curves_summary.csv")
    w = pd.read_csv(HERE / "simple_cost_loss_weights.csv", index_col=0)["simple: expected loss"]
    w = w / w.sum()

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

    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 3.15), sharex=True, sharey=True,
        gridspec_kw=dict(wspace=0.09),
    )

    for j, (period, title) in enumerate((("CV", "2024 cross-validation"), ("holdout", "Holdout"))):
        ax = axes[j]
        ax_w = ax.twinx()
        ax_w.bar(w.index, w.to_numpy(), width=0.008, color="#8c96a0", alpha=0.26, lw=0, zorder=0)
        ax_w.set_ylim(0, w.max() * 3.6)
        ax_w.set_yticks([0.0, 0.05, 0.10])
        if j == 1:
            ax_w.set_ylabel("Weight", color="0.35")
            ax_w.tick_params(axis="y", colors="0.35", labelsize=8)
        else:
            ax_w.tick_params(axis="y", labelright=False, length=0)

        ax.set_zorder(ax_w.get_zorder() + 1)
        ax.patch.set_visible(False)

        ax.axhline(0, color="0.35", lw=0.8, zorder=1)
        for model, (lab, col, ls, lw) in SERIES.items():
            d = s[s["period"].eq(period) & s["model"].eq(model)].sort_values("r")
            if d.empty:
                continue
            if d["runs"].iloc[0] > 1:
                ax.fill_between(d["r"], d["V_min"], d["V_max"], color=col, alpha=0.14, lw=0, zorder=2)
            ax.plot(d["r"], d["V"], color=col, ls=ls, lw=lw, label=lab,
                    zorder=4 if model == "SCQF" else 3, solid_capstyle="round")

        ax.set_title(title, fontsize=9.5, pad=5)
        ax.set_xlim(0.0, 0.51)
        ax.set_ylim(-0.75, 0.80)
        ax.set_xlabel("Cost–loss ratio $r$")
        if j == 0:
            ax.set_ylabel("Value $V(r)$")

    h, lab = axes[0].get_legend_handles_labels()
    h.append(Patch(facecolor="#8c96a0", alpha=0.35, edgecolor="none"))
    lab.append("User weight")
    fig.legend(
        h, lab, loc="lower center", ncol=5, frameon=False,
        bbox_to_anchor=(0.5, -0.145), columnspacing=1.6, handlelength=2.2, fontsize=9,
    )
    fig.savefig(HERE / "warning_decision_curves.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
