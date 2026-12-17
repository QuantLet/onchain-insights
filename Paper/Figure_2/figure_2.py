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
CHARCOAL = "#222222"


def fmt_dollars(x, _pos=None):
    if abs(x) < 1e-9:
        return "$0"
    if abs(x) < 1.0:
        return f"${x * 1e3:.0f}k"
    return f"${x:.0f}M" if abs(x - round(x)) < 1e-6 else f"${x:.1f}M"


def fmt_val(v_M: float) -> str:
    if v_M < 0.5:
        return f"${v_M * 1e3:.0f}k"
    if v_M < 1.0:
        return f"${v_M:.2f}M"
    return f"${v_M:.1f}M"


def fmt_slope(v_M: float) -> str:
    if v_M < 0.1:
        return f"${v_M * 1e3:.0f}k/tick"
    return f"${v_M:.2f}M/tick"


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
        2, 2, figsize=(12.4, 5.9),
        gridspec_kw={"height_ratios": [1.08, 1.0], "hspace": 0.28, "wspace": 0.20},
    )

    specs = [
        (snap_a, "(a) Globally imbalanced, locally even\n11 October 2025 (00:00 UTC)"),
        (snap_b, "(b) Globally balanced, locally uneven\n9 November 2025 (00:00 UTC)"),
    ]

    ymax_g = 25.5

    for col, (sp, title) in enumerate(specs):
        ax_g, ax_l = axes[0, col], axes[1, col]
        m, dn, up, imb, k = sp["m"], sp["dn"], sp["up"], sp["imb"], sp["k"]
        x_dn, y_dn = np.r_[-m[::-1], 0], np.r_[dn[::-1], 0.0]
        x_up, y_up = np.r_[0, m], np.r_[0.0, up]

        # Top row: Global ±50 ticks (shared y-scale)
        ax_g.axvspan(-3, 3, ymin=0.0, ymax=0.78, color="0.86", alpha=0.55, zorder=0)
        ax_g.fill_between(x_dn, 0, y_dn, step="mid", color=CRIMSON, alpha=0.20, lw=0)
        ax_g.step(x_dn, y_dn, where="mid", color=CRIMSON, lw=2.1)
        ax_g.fill_between(x_up, 0, y_up, step="mid", color=BLUE, alpha=0.20, lw=0)
        ax_g.step(x_up, y_up, where="mid", color=BLUE, lw=2.1)
        ax_g.axvline(0, ymin=0.0, ymax=0.78, color=CHARCOAL, ls="--", lw=1.15)

        ax_g.set_xlim(-51, 51)
        ax_g.set_ylim(0, ymax_g)
        ax_g.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_g.yaxis.set_major_formatter(FuncFormatter(fmt_dollars))
        ax_g.set_title(title, pad=8)

        ax_g.text(-47, dn[-1] + 1.2, fmt_val(dn[-1]), color=CRIMSON, fontsize=10.8, fontweight="bold", ha="left")
        ax_g.text(47, up[-1] + 1.2, fmt_val(up[-1]), color=BLUE, fontsize=10.8, fontweight="bold", ha="right")
        ax_g.text(0.50, 0.93, f"Global imbalance = {imb:+.2f}", transform=ax_g.transAxes,
                  fontsize=10.5, color=CHARCOAL, fontweight="bold", ha="center", va="top")

        # Bottom row: Local ±5 ticks (panel-specific y-scale to expose local symmetry/asymmetry)
        z = 5
        ax_l.axvspan(-3, 3, color="0.86", alpha=0.35, zorder=0)
        ax_l.fill_between(np.r_[-np.arange(1, z + 1)[::-1], 0], 0, np.r_[dn[:z][::-1], 0.0],
                          step="mid", color=CRIMSON, alpha=0.18, lw=0)
        ax_l.step(np.r_[-np.arange(1, z + 1)[::-1], 0], np.r_[dn[:z][::-1], 0.0],
                  where="mid", color=CRIMSON, lw=2.2)
        ax_l.fill_between(np.r_[0, np.arange(1, z + 1)], 0, np.r_[0.0, up[:z]],
                          step="mid", color=BLUE, alpha=0.18, lw=0)
        ax_l.step(np.r_[0, np.arange(1, z + 1)], np.r_[0.0, up[:z]],
                  where="mid", color=BLUE, lw=2.2)
        ax_l.axvline(0, color=CHARCOAL, ls="--", lw=1.15)

        sdn, sup = sp["slope_dn"], sp["slope_up"]
        ax_l.plot([0, -3.0], [0, 3.0 * sdn], color=CHARCOAL, ls=":", lw=1.8)
        ax_l.plot([0, 3.0], [0, 3.0 * sup], color=CHARCOAL, ls=":", lw=1.8)
        ax_l.scatter([-1], [dn[0]], color=CRIMSON, s=36, zorder=5)
        ax_l.scatter([1], [up[0]], color=BLUE, s=36, zorder=5)

        ymax_l = max(dn[z - 1], up[z - 1], 3.0 * max(sdn, sup)) * 1.48
        ax_l.set_xlim(-5.4, 5.4)
        ax_l.set_ylim(0, ymax_l)
        ax_l.set_xticks([-5, -3, -1, 0, 1, 3, 5])
        ax_l.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax_l.yaxis.set_major_formatter(FuncFormatter(fmt_dollars))
        ax_l.set_xlabel(f"Tick displacement $m$ from current tick ($k_t = {k:+d}$)", labelpad=5)

        ax_l.text(-5.05, ymax_l * 0.93, f"1-tick: {fmt_val(dn[0])}\nslope: {fmt_slope(sdn)}",
                  fontsize=10.0, color=CRIMSON, fontweight="bold", va="top", ha="left")
        ax_l.text(5.05, ymax_l * 0.93, f"1-tick: {fmt_val(up[0])}\nslope: {fmt_slope(sup)}",
                  fontsize=10.0, color=BLUE, fontweight="bold", va="top", ha="right")

        if col == 0:
            ax_g.set_ylabel("Global swap size ($)\n(±50 ticks)")
            ax_l.set_ylabel("Local swap size ($)\n(±5 ticks)")
        else:
            ax_g.tick_params(labelleft=False)

    fig.align_ylabels(axes[:, 0])

    handles = [
        Patch(facecolor=CRIMSON, edgecolor=CRIMSON, alpha=0.7, label="Buy USDT (price down)"),
        Patch(facecolor=BLUE, edgecolor=BLUE, alpha=0.7, label="Buy USDC (price up)"),
        Patch(facecolor="0.86", edgecolor="0.6", alpha=0.7, label="Local ±3-tick window"),
        Line2D([0], [0], color=CHARCOAL, ls=":", lw=1.8, label="3-tick local slope"),
        Line2D([0], [0], color=CHARCOAL, ls="--", lw=1.15, label="Current pool tick"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
        columnspacing=1.15,
        handletextpad=0.45,
        fontsize=10.6,
    )
    fig.savefig(HERE / "swap_size_curves.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


if __name__ == "__main__":
    main()
