"""Generate Figure 3: Peg-centered log-liquidity curve, degree-7 Gegenbauer
reconstruction, residual, and 2025-2026 Gegenbauer score series (alpha = 0.1).

Output (dpi=300, transparent background):
- gegenbauer_curve_reconstruction.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OBS = "#222222"
FIT = "#dc143c"
RES = "#6250d6"
BLUE = "#155799"
MARK = "#d95f02"


def main():
    curve = pd.read_csv(HERE / "curve_snapshot_20260309.csv")
    scores_df = pd.read_csv(HERE / "gegenbauer_scores_2025_2026.csv")
    snap_df = pd.read_csv(HERE / "snapshot_scores_20260309.csv")

    x = curve["x"].to_numpy()
    obs = curve["obs_logL"].to_numpy()
    fit = curve["fit_logL"].to_numpy()
    t_plot = pd.to_datetime(scores_df["timestamp"], utc=True)
    snap_ts = pd.to_datetime(snap_df["timestamp"].iloc[0], utc=True)
    degrees = (1, 2, 3, 4, 5, 6, 7)

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.linewidth": 0.75,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
    })

    fig = plt.figure(figsize=(8.8, 4.45))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.08], wspace=0.28)

    left = outer[0].subgridspec(2, 1, height_ratios=[3.1, 1.15], hspace=0.08)
    ax_c = fig.add_subplot(left[0])
    ax_r = fig.add_subplot(left[1], sharex=ax_c)

    ax_c.plot(x, obs, color=OBS, lw=1.55, label="Observed log-liquidity")
    ax_c.plot(x, fit, color=FIT, lw=1.55, ls=(0, (4, 2)), label="Gegenbauer reconstruction")
    ax_c.axvline(0, color="0.6", lw=0.8, ls=":", label="Peg")
    ax_c.set_ylabel(r"$\log L_t(x)$")
    ax_c.tick_params(labelbottom=False)
    ax_c.set_title("9 March 2026, 16:00 UTC", fontsize=9, pad=5)

    ax_r.plot(x, obs - fit, color=RES, lw=1.15, label="Residual")
    ax_r.axhline(0, color="0.55", lw=0.6)
    ax_r.axvline(0, color="0.6", lw=0.8, ls=":")
    ax_r.set_ylabel("Residual")
    ax_r.set_xlabel("Normalized tick position $x$")
    ax_r.set_xlim(-1.02, 1.02)

    right = outer[1].subgridspec(len(degrees), 1, hspace=0.14)
    axes_ts = []
    for idx, k in enumerate(degrees):
        ax = fig.add_subplot(right[idx], sharex=axes_ts[0] if axes_ts else None)
        axes_ts.append(ax)
        y = scores_df[f"beta_{k}"].to_numpy()
        snap_val = float(snap_df[f"beta_{k}"].iloc[0])
        ax.axhline(0, color="0.78", lw=0.55, zorder=1)
        ax.plot(t_plot, y, color=BLUE, lw=0.9, zorder=2,
                label=r"Score $\beta_{t,k}$" if idx == 0 else None)
        ax.axvline(snap_ts, color=MARK, lw=1.0, ls="--", alpha=0.9, zorder=3)
        ax.scatter([snap_ts], [snap_val], color=MARK, edgecolor="white", linewidth=0.6, s=25, zorder=4)

        ylo, yhi = np.nanmin(y), np.nanmax(y)
        pad = 0.16 * (yhi - ylo if yhi > ylo else 1.0)
        ax.set_ylim(ylo - pad, yhi + pad)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2))
        ax.tick_params(axis="y", labelsize=7.3, length=2.5, pad=2)
        ax.tick_params(axis="x", labelbottom=(idx == len(degrees) - 1), labelsize=8)
        ax.set_ylabel(rf"$\beta_{{{k}}}$", rotation=0, ha="right", va="center", labelpad=5, fontsize=8.5)
        ax.set_xlim(t_plot.iloc[0], t_plot.iloc[-1])

    fig.align_ylabels(axes_ts)
    axes_ts[0].set_title(r"Gegenbauer scores ($\alpha = 0.1$)", fontsize=9, pad=5)
    locator = mdates.MonthLocator(bymonth=(1, 4, 7, 10))
    axes_ts[-1].xaxis.set_major_locator(locator)
    axes_ts[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes_ts[-1].set_xlabel("Date (UTC)")

    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    h3, l3 = axes_ts[0].get_legend_handles_labels()
    mark_handle = Line2D([0], [0], color=MARK, lw=1.0, ls="--", marker="o",
                         markersize=4.5, markerfacecolor=MARK, markeredgecolor="white",
                         markeredgewidth=0.6)
    fig.legend(h1 + h2 + h3 + [mark_handle], l1 + l2 + l3 + ["9 Mar 2026"],
               loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.055),
               columnspacing=1.1, handletextpad=0.45, fontsize=8)
    fig.savefig(HERE / "gegenbauer_curve_reconstruction.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
