"""Generate Figure 7 (Appendix A): Heatmaps of peg-centered and price-centered
log-liquidity curves for the Uniswap V3 USDC/USDT 0.01% pool.

Output (dpi=300, transparent background):
- log_liquidity_heatmaps.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def plot_heatmap(Z, x, dates, ax, title):
    vmin, vmax = np.nanpercentile(Z, [2, 98])
    im = ax.imshow(
        Z,
        aspect="auto",
        origin="lower",
        extent=[x.min(), x.max(), 0, len(dates) - 1],
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("normalised tick")
    ax.set_ylabel("time")
    locs = np.linspace(0, len(dates) - 1, 6).astype(int)
    ax.set_yticks(locs)
    ax.set_yticklabels([str(dates[i]) for i in locs])
    return im


def main():
    data = np.load(HERE / "liquidity_heatmaps_demeaned.npz", allow_pickle=False)
    x = data["x"].astype(float)
    dates = data["dates"]
    Z_peg = data["Z_peg"].astype(float)
    Z_price = data["Z_price"].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [0.8, 1]}, sharey=True)
    plot_heatmap(Z_peg, x, dates, axes[0], "Peg-centered log-liquidity curve")
    im1 = plot_heatmap(Z_price, x, dates, axes[1], "Price-centered log-liquidity curve")
    fig.colorbar(im1, ax=axes[1], shrink=0.8, label="demeaned logL")
    plt.tight_layout()
    fig.savefig(HERE / "log_liquidity_heatmaps.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
