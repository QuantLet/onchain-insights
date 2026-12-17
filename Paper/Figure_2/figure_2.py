"""Generate Figure 2: Global vs. local liquidity imbalance in Uniswap V3 USDC-USDT (0.01%).

Compares two observed snapshots from the 2025 holdout:
- (a) 11 October 2025, 00:00 UTC (k_t = -18): globally imbalanced (-0.95; $456k vs $20.3M),
      locally thin and symmetric ($31k/tick vs $32k/tick over the first three ticks).
- (b) 9 November 2025, 00:00 UTC (k_t = +2): globally balanced (-0.01; $11.6M vs $11.0M),
      locally asymmetric ($1.23M/tick vs $3.33M/tick over the first three ticks).

Output (dpi=300, transparent background):
- swap_size_curves.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BLUE = "#155799"
CRIMSON = "#dc143c"
SLOPE = "#111111"
REF_TICK = "0.50"


def fmt_dollars(x, _pos=None):
    if abs(x) < 1e-9:
        return "$0"
    if abs(x) < 1.0:
        return f"${x * 1e3:.0f}k"
    return f"${x:.0f}M" if abs(x - round(x)) < 1e-6 else f"${x:.1f}M"


def load_snapshot(csv_path: Path, k_max: int = 50) -> dict:
    snap = pd.read_csv(csv_path)
    k = int(snap["poolTick"].iloc[0])
    L_map = snap.set_index("tickLower")["active_liquidity_L"].astype(float)
    s = lambda t: 1.0001 ** (t / 2.0)

    up = np.cumsum([L_map.get(t, 0.0) * (s(t + 1) - s(t)) for t in range(k, k + k_max)]) / 1e12
    dn = np.cumsum([L_map.get(t, 0.0) * (1.0 / s(t) - 1.0 / s(t + 1)) for t in range(k - 1, k - k_max - 1, -1)]) / 1e12
    m = np.arange(1, k_max + 1)
    imb = float((dn.sum() - up.sum()) / (dn.sum() + up.sum()))

    return {
        "k": k,
        "m": m,
        "dn": dn,
        "up": up,
        "imb": imb,
        "slope_dn": float(np.sum(dn[:3]) / 6.0),
        "slope_up": float(np.sum(up[:3]) / 6.0),
    }


def main():
    snap_a = load_snapshot(HERE / "liquidity_snapshot_20251011.csv")
    snap_b = load_snapshot(HERE / "liquidity_snapshot_20251109.csv")

    plt.rcParams.update({
        "font.size": 11.5,
        "axes.titlesize": 12.2,
        "axes.labelsize": 12.0,
        "xtick.labelsize": 10.8,
        "ytick.labelsize": 10.8,
        "legend.fontsize": 10.8,
        "axes.linewidth": 1.15,
        "axes.edgecolor": "black",
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.bottom": True,
        "axes.spines.left": True,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
    })

    fig, axes = plt.subplots(
        2, 2, figsize=(12.2, 5.75),
        gridspec_kw={"height_ratios": [1.0, 1.08], "hspace": 0.25, "wspace": 0.18},
    )

    specs = [
        (snap_a, "(a) 11 October 2025, 00:00 UTC"),
        (snap_b, "(b) 9 November 2025, 00:00 UTC"),
    ]

    ymax_g = 22.5

    for col, (sp, title) in enumerate(specs):
        ax_g, ax_l = axes[0, col], axes[1, col]
        m, dn, up, k = sp["m"], sp["dn"], sp["up"], sp["k"]
        x_dn, y_dn = np.r_[-m[::-1], 0], np.r_[dn[::-1], 0.0]
        x_up, y_up = np.r_[0, m], np.r_[0.0, up]

        # Top row: Global ±50 ticks (clean, no in-plot text)
        ax_g.axvspan(-3, 3, color="0.88", alpha=0.55, zorder=0)
        ax_g.fill_between(x_dn, 0, y_dn, step="mid", color=CRIMSON, alpha=0.22, lw=0)
        ax_g.step(x_dn, y_dn, where="mid", color=CRIMSON, lw=2.0)
        ax_g.fill_between(x_up, 0, y_up, step="mid", color=BLUE, alpha=0.22, lw=0)
        ax_g.step(x_up, y_up, where="mid", color=BLUE, lw=2.0)
        ax_g.axvline(0, color=REF_TICK, ls=":", lw=1.1, zorder=3)

        ax_g.set_xlim(-51, 51)
        ax_g.set_ylim(0, ymax_g)
        ax_g.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_g.yaxis.set_major_formatter(FuncFormatter(fmt_dollars))
        ax_g.set_title(title, pad=8)

        # Bottom row: Local ±5 ticks with prominent 3-tick slope lines
        z = 5
        ax_l.axvspan(-3, 3, color="0.88", alpha=0.40, zorder=0)
        ax_l.fill_between(np.r_[-np.arange(1, z + 1)[::-1], 0], 0, np.r_[dn[:z][::-1], 0.0],
                          step="mid", color=CRIMSON, alpha=0.14, lw=0)
        ax_l.step(np.r_[-np.arange(1, z + 1)[::-1], 0], np.r_[dn[:z][::-1], 0.0],
                  where="mid", color=CRIMSON, lw=1.8, alpha=0.85, zorder=3)
        ax_l.fill_between(np.r_[0, np.arange(1, z + 1)], 0, np.r_[0.0, up[:z]],
                          step="mid", color=BLUE, alpha=0.14, lw=0)
        ax_l.step(np.r_[0, np.arange(1, z + 1)], np.r_[0.0, up[:z]],
                  where="mid", color=BLUE, lw=1.8, alpha=0.85, zorder=3)
        ax_l.axvline(0, color=REF_TICK, ls=":", lw=1.1, zorder=2)

        sdn, sup = sp["slope_dn"], sp["slope_up"]
        # Prominent 3-tick local slope lines extending across ±3.5 ticks with clean endpoint markers
        reach = 3.6
        ax_l.plot([0, -reach], [0, reach * sdn], color=SLOPE, ls="--", lw=2.5, zorder=5)
        ax_l.plot([0, reach], [0, reach * sup], color=SLOPE, ls="--", lw=2.5, zorder=5)
        ax_l.scatter([-3, 3], [3.0 * sdn, 3.0 * sup], color=SLOPE, edgecolor="white",
                     linewidth=0.9, s=42, zorder=6)

        ymax_l = max(dn[z - 1], up[z - 1], reach * max(sdn, sup)) * 1.12
        ax_l.set_xlim(-5.3, 5.3)
        ax_l.set_ylim(0, ymax_l)
        ax_l.set_xticks([-5, -3, -1, 0, 1, 3, 5])
        ax_l.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_l.yaxis.set_major_formatter(FuncFormatter(fmt_dollars))
        ax_l.set_xlabel(f"Tick displacement $m$ from current tick ($k_t = {k:+d}$)", labelpad=5)

        if col == 0:
            ax_g.set_ylabel("Global swap size ($)\n(±50 ticks)")
            ax_l.set_ylabel("Local swap size ($)\n(±5 ticks)")
        else:
            ax_g.tick_params(labelleft=False)

    fig.align_ylabels(axes[:, 0])

    handles = [
        Patch(facecolor=CRIMSON, edgecolor=CRIMSON, alpha=0.75, label="Buy USDT (price down)"),
        Patch(facecolor=BLUE, edgecolor=BLUE, alpha=0.75, label="Buy USDC (price up)"),
        Patch(facecolor="0.88", edgecolor="0.65", alpha=0.75, label="Local ±3-tick window"),
        Line2D([0], [0], color=SLOPE, ls="--", lw=2.5, marker="o", markersize=5.5,
               markerfacecolor=SLOPE, markeredgecolor="white", markeredgewidth=0.8,
               label="3-tick local slope"),
        Line2D([0], [0], color=REF_TICK, ls=":", lw=1.2, label="Current pool tick"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.045),
        columnspacing=1.1,
        handletextpad=0.45,
        fontsize=10.6,
    )
    fig.savefig(HERE / "swap_size_curves.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    main()
