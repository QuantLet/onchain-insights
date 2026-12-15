"""Generate Figure 6: Percentage change in forecast losses vs. full SCQF
in calm and stressed holdout forecast origins (six seeds per variant).

Output (dpi=300, transparent background):
- scqf_ablation_stress.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG_ORDER = [
    ("core_features", "Core features"),
    ("no_liq_shape", "No liquidity shape"),
    ("price_only", "Price only"),
    ("no_gpd", "No GPD tails"),
    ("gaussian", "Gaussian output"),
]
SHOW = ["CRPS", "twCRPS", "QL 1%", "QL 99%"]
SHORT = {
    "Core features": "Core feat.",
    "No liquidity shape": "No liq. shape",
    "Price only": "Price only",
    "No GPD tails": "No GPD",
    "Gaussian output": "Gaussian",
}


def main():
    t = pd.read_csv(HERE / "scqf_ablation_stress.csv")
    idx = t.set_index(["variant", "regime", "metric"])
    n_o = t[t["variant"].eq("full")].groupby("regime")["n_origins"].first()
    nc, ns = int(n_o["calm"]), int(n_o["stressed"])

    avail = [(v, nm) for v, nm in FIG_ORDER if v in idx.index.get_level_values(0)]
    col = {"calm": "#1f77b4", "stressed": "#dc143c"}

    fig, axes = plt.subplots(1, len(SHOW), figsize=(11, 3.6), sharey=True)
    y = np.arange(len(avail))[::-1]
    for ax, metric in zip(axes, SHOW):
        for off, regime in ((0.17, "calm"), (-0.17, "stressed")):
            q = idx.loc[[(v, regime, metric) for v, _ in avail]]
            ax.errorbar(
                q["pct"], y + off,
                xerr=[q["pct"] - q["ci95_low"], q["ci95_high"] - q["pct"]],
                fmt="o", ms=5, lw=1.5, color=col[regime], capsize=2, label=regime.capitalize(),
            )
        ax.axvline(0, color="0.4", lw=0.8)
        ax.axhline(y[2] - 0.5, color="0.75", lw=0.8, ls=":")
        ax.set_title(metric, fontsize=10)
        ax.set_xlabel("% change vs full SCQF")

    axes[0].set_yticks(y, [SHORT.get(nm, nm) for _, nm in avail])
    h, _ = axes[0].get_legend_handles_labels()
    fig.legend(h, [f"Calm ({nc:,} origins)", f"Stressed ({ns:,} origins)"],
               frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "scqf_ablation_stress.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
