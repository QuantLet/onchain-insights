"""Generate Figure 8: Spatial filtering of LP widths, joint (K, alpha) 1-tick
noise pass-through, and rolling effective ticks M_eff vs. spatial BIC K_t*.

Inputs (local):
- lp_exact_widths_1_50.csv
- rolling_meff_bic_unclipped.csv

Output (dpi=300, transparent background):
- gegenbauer_spatial_filter.png
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from scipy.special import betainc, eval_gegenbauer

HERE = Path(__file__).resolve().parent

BLUE = "#155799"
CRIMSON = "#dc143c"
BLACK = "#222222"
SLATE = "#637381"

X = np.arange(-50, 51, dtype=float) / 50.0
M = len(X)
KS_SHOW = [2, 4, 6, 7, 8, 10, 12, 15]
ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def integrated_weights(alpha: float) -> np.ndarray:
    bounds = np.r_[-1.0, (X[1:] + X[:-1]) / 2.0, 1.0]
    w = np.diff(betainc(alpha + 0.5, alpha + 0.5, (1.0 + bounds) / 2.0))
    return w / w.mean()


def hat_mat(alpha: float, k: int, w: np.ndarray) -> np.ndarray:
    Phi = np.column_stack([eval_gegenbauer(d, alpha, X) for d in range(k + 1)])
    Phi /= np.sqrt(np.sum(w[:, None] * Phi ** 2, axis=0))[None, :]
    G = Phi.T @ (w[:, None] * Phi)
    return Phi @ np.linalg.solve(G, (w[:, None] * Phi).T)


def weighted_kde_on_logw(ws: np.ndarray, weights: np.ndarray, grid_w: np.ndarray, bw_log: float = 0.30) -> np.ndarray:
    lw = np.log(ws.astype(float))
    lg = np.log(grid_w)
    diff = (lg[:, None] - lw[None, :]) / bw_log
    kern = np.exp(-0.5 * diff ** 2) / (np.sqrt(2.0 * np.pi) * bw_log)
    w = weights / np.sum(weights)
    return kern @ w


def main():
    wdf = pd.read_csv(HERE / "lp_exact_widths_1_50.csv")
    roll_df = pd.read_csv(HERE / "rolling_meff_bic_unclipped.csv")
    win_dates = pd.to_datetime(roll_df["date"], utc=True)

    ws = wdf["W"].to_numpy()
    l_pct = wdf["l_pct"].to_numpy()
    t_pct = wdf["tvl_pct"].to_numpy()

    # Exact joint (K, alpha) 1-tick noise variance pass-through tr(H H^T) / M (%)
    noise_mat = np.empty((len(ALPHAS), len(KS_SHOW)))
    H7 = None
    for ri, a in enumerate(ALPHAS):
        w = integrated_weights(a)
        for ci, k in enumerate(KS_SHOW):
            H = hat_mat(a, k, w)
            noise_mat[ri, ci] = 100.0 * float(np.sum(H ** 2) / M)
            if a == 0.1 and k == 7:
                H7 = H

    # Placement-averaged boxcar transfer G_7(W) across W = 1..50
    g7 = np.empty(len(ws))
    for wi, W in enumerate(ws):
        n_pos = M - W + 1
        S = np.zeros((M, n_pos))
        for i in range(n_pos):
            S[i:i + W, i] = 1.0 / np.sqrt(W)
        g7[wi] = float(np.mean(np.sum((H7 @ S) ** 2, axis=0)))

    grid_w = np.geomspace(1.0, 50.0, 300)
    g7_grid = np.interp(grid_w, ws, g7)
    kde_l = weighted_kde_on_logw(ws, l_pct, grid_w, bw_log=0.30)
    kde_t = weighted_kde_on_logw(ws, t_pct, grid_w, bw_log=0.30)
    kde_l_pass = kde_l * g7_grid
    kde_t_pass = kde_t * g7_grid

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

    fig = plt.figure(figsize=(13.2, 3.55))
    outer = gridspec.GridSpec(1, 3, wspace=0.29)
    left = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.14)
    ax1_t = fig.add_subplot(left[0])
    ax1_b = fig.add_subplot(left[1], sharex=ax1_t)
    ax2 = fig.add_subplot(outer[1])
    ax3 = fig.add_subplot(outer[2])

    # Panel (a): Stacked log-width KDE before & after K=7 filter
    ax1_t.plot(grid_w, kde_l, color=CRIMSON, ls="--", lw=1.3, zorder=3)
    ax1_t.fill_between(grid_w, 0, kde_l, color=CRIMSON, alpha=0.14, lw=0, zorder=1)
    ax1_t.plot(grid_w, kde_l_pass, color=CRIMSON, ls="-", lw=1.8, zorder=4)
    ax1_t.fill_between(grid_w, 0, kde_l_pass, color=CRIMSON, alpha=0.58, lw=0, zorder=2)
    ax1_t.set_ylim(0, kde_l.max() * 1.16)
    ax1_t.set_yticks([])
    ax1_t.set_ylabel(r"Raw $L$", fontsize=8.4, color=CRIMSON, fontweight="bold")
    ax1_t.tick_params(axis="x", bottom=False, labelbottom=False)
    ax1_t.set_title(r"(a) LP width density before & after $K=7$", fontsize=9.2, pad=6)
    ax1_t.text(46.0, kde_l.max() * 0.96, "Narrow spikes\nattenuated", fontsize=7.2, color=CRIMSON, ha="right", va="top")

    ax1_b.plot(grid_w, kde_t, color=BLUE, ls="--", lw=1.3, zorder=3)
    ax1_b.fill_between(grid_w, 0, kde_t, color=BLUE, alpha=0.14, lw=0, zorder=1)
    ax1_b.plot(grid_w, kde_t_pass, color=BLUE, ls="-", lw=1.8, zorder=4)
    ax1_b.fill_between(grid_w, 0, kde_t_pass, color=BLUE, alpha=0.58, lw=0, zorder=2)
    ax1_b.set_xscale("log")
    ax1_b.set_xlim(1.0, 50.0)
    ax1_b.set_ylim(0, kde_t.max() * 1.18)
    ax1_b.set_yticks([])
    ax1_b.set_xticks([1, 2, 5, 10, 20, 50])
    ax1_b.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax1_b.minorticks_off()
    ax1_b.set_ylabel("TVL", fontsize=8.4, color=BLUE, fontweight="bold")
    ax1_b.set_xlabel(r"LP width $W$ (ticks, log scale)", fontsize=8.3)
    ax1_b.text(1.15, kde_t.max() * 0.98, "Broad TVL\npreserved", fontsize=7.2, color=BLUE, ha="left", va="top")

    handles1 = [
        Patch(facecolor=CRIMSON, alpha=0.18, edgecolor=CRIMSON, ls="--", lw=1.0),
        Patch(facecolor=CRIMSON, alpha=0.65, edgecolor=CRIMSON, lw=1.0),
        Patch(facecolor=BLUE, alpha=0.18, edgecolor=BLUE, ls="--", lw=1.0),
        Patch(facecolor=BLUE, alpha=0.65, edgecolor=BLUE, lw=1.0),
    ]
    leg1 = ax1_b.legend(
        handles1, [r"Raw $L$", r"$L$ passed", "TVL", "TVL passed"],
        loc="upper center", bbox_to_anchor=(0.5, -0.49),
        ncol=2, frameon=False, fontsize=7.5, columnspacing=0.85, handlelength=1.45, handletextpad=0.35,
    )

    # Panel (b): Joint (K, alpha) 1-tick noise pass-through heatmap
    norm = mcolors.LogNorm(vmin=3.0, vmax=120.0)
    im2 = ax2.imshow(np.clip(noise_mat, 3.0, 120.0), aspect="auto", origin="lower", cmap="RdYlBu_r", norm=norm)
    for r in range(len(ALPHAS)):
        for c in range(len(KS_SHOW)):
            v = noise_mat[r, c]
            txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
            col = "white" if (v <= 5.5 or v >= 45.0) else BLACK
            fw = "bold" if (KS_SHOW[c] == 7 and ALPHAS[r] == 0.1) else "normal"
            ax2.text(c, r, txt, ha="center", va="center", fontsize=6.7, color=col, fontweight=fw)

    ax2.add_patch(Rectangle((KS_SHOW.index(7) - 0.5, ALPHAS.index(0.1) - 0.5), 1.0, 1.0,
                            fill=False, edgecolor=CRIMSON, lw=2.0, zorder=6))
    ax2.axvline(KS_SHOW.index(10) + 0.5, color=BLACK, ls="--", lw=1.05, zorder=5)
    ax2.axhline(ALPHAS.index(1.0) + 0.5, color=BLACK, ls="--", lw=1.05, zorder=5)
    ax2.set_xticks(range(len(KS_SHOW)))
    ax2.set_xticklabels([str(k) for k in KS_SHOW], fontsize=8.0)
    ax2.set_yticks(range(len(ALPHAS)))
    ax2.set_yticklabels([f"{a:g}" for a in ALPHAS], fontsize=8.0)
    ax2.set_xlabel(r"Truncation degree $K$", fontsize=8.5)
    ax2.set_ylabel(r"Gegenbauer parameter $\alpha$", fontsize=8.5)
    ax2.set_title(r"(b) 1-tick noise pass-through (%)", fontsize=9.2, pad=6)
    cbar2 = fig.colorbar(im2, ax=ax2, orientation="horizontal", pad=0.24, fraction=0.055, aspect=24)
    cbar2.set_ticks([3, 10, 30, 100])
    cbar2.set_ticklabels(["3%", "10%", "30%", "≥100%"])
    cbar2.ax.tick_params(labelsize=7.3)

    # Panel (c): Rolling 30-day M_eff and spatial BIC K_t* vs. fixed K=7
    ax3.fill_between(win_dates, 0, roll_df["m_eff"], color=SLATE, alpha=0.12, lw=0, zorder=1)
    ax3.plot(win_dates, roll_df["m_eff"], color=SLATE, lw=1.4, zorder=2, label=r"Effective ticks $M_{\mathrm{eff}}$")
    ax3.step(win_dates, roll_df["k_bic_eff"], where="post", color=BLUE, lw=1.65, zorder=3, label=r"Spatial BIC $K_t^*$")
    ax3.axhline(7, color=CRIMSON, ls="--", lw=1.75, zorder=4, label=r"Fixed $K=7$")
    ax3.set(xlim=(win_dates.iloc[0], win_dates.iloc[-1]), ylim=(0, 45),
            xlabel="Window end date", ylabel="Degrees / effective ticks")
    ax3.set_yticks([0, 7, 15, 25, 35, 45])
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.set_title(r"(c) Rolling $M_{\mathrm{eff}}$ and spatial BIC", fontsize=9.2, pad=6)
    leg3 = ax3.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.22),
        ncol=2, frameon=False, fontsize=7.5, columnspacing=0.85, handlelength=1.8, handletextpad=0.35,
    )

    out_png = HERE / "gegenbauer_spatial_filter.png"
    fig.savefig(out_png, dpi=300, transparent=True, bbox_inches="tight",
                bbox_extra_artists=(leg1, leg3))
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
