"""Generate Figure 8 (Appendix A): Rolling FPCA eigenvalue decay and cumulative
proportion of variance explained (CPVE) for peg- and price-centered curves.

Output (dpi=300, transparent background):
- uniswap_liquidity_pca_analysis.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    data = np.load(HERE / "rolling_fpca_summary.npz", allow_pickle=False)
    t_end = pd.to_datetime(data["t_end"], utc=True)
    Ks = data["Ks"].tolist()
    eigs_peg = data["eigs_peg"]
    eigs_price = data["eigs_price"]
    cpve_peg = data["cpve_peg"]
    cpve_price = data["cpve_price"]

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(nrows=2, ncols=2, height_ratios=[1, 1], hspace=0.25, wspace=0.25)

    t_num = mdates.date2num(t_end.to_pydatetime())
    norm = Normalize(vmin=t_num.min(), vmax=t_num.max())
    cmap = plt.cm.Blues_r
    sm = ScalarMappable(norm=norm, cmap=cmap)
    idx = np.arange(1, eigs_peg.shape[1] + 1)
    k_colors = plt.cm.coolwarm(np.linspace(0.05, 0.95, len(Ks)))

    panels = (
        (0, eigs_peg, cpve_peg, "Liquidity around peg tick"),
        (1, eigs_price, cpve_price, "Liquidity around current price tick"),
    )
    for col_i, eigs, cpve, title in panels:
        ax_top = fig.add_subplot(gs[0, col_i])
        ax_bot = fig.add_subplot(gs[1, col_i])

        for i in range(eigs.shape[0]):
            ax_top.plot(idx, eigs[i], color=cmap(norm(t_num[i])), lw=1.5, alpha=0.25)
        ax_top.set_yscale("log")
        ax_top.set_ylabel("Eigenvalue (log scale)")
        ax_top.set_xlabel("Ordered Eigenvalue Index")
        ax_top.set_xlim(0, 50)
        ax_top.set_title(title)
        cbar = fig.colorbar(sm, ax=ax_top, pad=0.02)
        cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter("%b %Y", tz=mdates.UTC))
        cbar.set_label("Window start")

        for row_k, (K, col) in enumerate(zip(Ks, k_colors)):
            ax_bot.plot(t_end, cpve[row_k], lw=2.0, color=col, label=f"K={K}")
        ax_bot.axhline(0.90, color="k", ls="--", lw=1)
        ax_bot.axhline(0.95, color="k", ls="--", lw=1)
        ax_bot.set_ylim(0.80, 1.00)
        ax_bot.set_ylabel("Cumulative PVE")
        ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y", tz=mdates.UTC))
        ax_bot.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax_bot.legend(loc="best", frameon=True)

    fig.savefig(HERE / "uniswap_liquidity_pca_analysis.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
