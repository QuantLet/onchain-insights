"""Generate Figure 1: Liquidity near parity in Curve 3pool and Uniswap V3.

Outputs (dpi=300, transparent background):
- curve_liquidity_paper.png  (panel a: StableSwap liquidity density)
- liquidity_positions.png    (panel b: Uniswap V3 active liquidity positions)
- price_vs_composition.png   (panel c: 3pool minus Uniswap V3 gaps)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGSIZE, AXES = (7, 7.4), (0.15, 0.22, 0.81, 0.76)


def get_D(xp, A, n_iter=256):
    n = len(xp)
    S = sum(xp)
    if S == 0:
        return 0.0
    D, Ann = S, A * n
    for _ in range(n_iter):
        D_prev, D_P = D, D
        for x in xp:
            D_P = D_P * D / (x * n)
        D = (Ann * S + D_P * n) * D / ((Ann - 1) * D + (n + 1) * D_P)
        if abs(D - D_prev) <= 1e-12 * D:
            break
    return D


def get_y(x, D, A, n_iter=256):
    n, Ann = 2, A * 2
    c = (D * D / (x * n)) * D / (Ann * n)
    b = x + D / Ann
    y = D
    for _ in range(n_iter):
        y_prev = y
        y = (y * y + c) / (2 * y + b - D)
        if abs(y - y_prev) <= 1e-12 * y:
            break
    return y


def curve_spot_price(x, D, A, eps=1e-6):
    return -(get_y(x * (1.0 + eps), D, A) - get_y(x, D, A)) / (x * eps)


def curve_effective_liquidity_vs_price(A, x0=1.0, y0=1.0, P_min=0.995, P_max=1.005,
                                       x_min=0.1, x_max=5.0, n_x=3000, n_P=600):
    D = get_D([x0, y0], A)
    xs = np.logspace(np.log10(x_min), np.log10(x_max), n_x)
    Ps = np.array([curve_spot_price(x, D, A) for x in xs])
    idx = np.argsort(Ps)
    P_grid = np.linspace(P_min, P_max, n_P)
    x_of_P = np.interp(P_grid, Ps[idx], xs[idx])
    dP = np.gradient(P_grid)
    dx = np.gradient(x_of_P)
    L_eff = np.abs(dx / dP) * (P_grid ** 1.5)
    return P_grid, L_eff


def plot_panel_a():
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES)
    for A in (100, 500, 1000, 4000):
        P, L = curve_effective_liquidity_vs_price(A=A)
        ax.plot(P, L / L.max(), lw=2, label=f"A={A}", color=mpl.colormaps["coolwarm"](A / 4000))
    ax.set_xlabel("Price")
    ax.set_ylabel("Normalized liquidity density")
    ax.tick_params(direction="out")
    ax.legend(ncols=4, frameon=False, bbox_to_anchor=(0.5, -0.115), loc="upper center", fontsize=11.5)
    fig.savefig(HERE / "curve_liquidity_paper.png", dpi=300, transparent=True)
    plt.close(fig)


def plot_panel_b():
    pos = pd.read_csv(HERE / "positions_snapshot_20260406.csv")
    rec = pd.read_csv(HERE / "recorded_curve_snapshot_20260406.csv")
    ticks = rec["tick"].to_numpy()
    half = int(-ticks.min())
    recorded = rec["L_scaled"].to_numpy()
    price_tick = float(rec["price_tick"].iloc[0])

    cover = (pos["tickLower"].to_numpy()[:, None] <= ticks) & (ticks < pos["tickUpper"].to_numpy()[:, None])
    height = cover * pos["L_scaled"].to_numpy()[:, None]
    bottom = np.cumsum(height, axis=0) - height

    cmap = plt.colormaps["Blues"]
    norm = LogNorm(vmin=pos["L_scaled"].max() / 1e3, vmax=pos["L_scaled"].max())
    rects, cols = [], []
    for i, L_val in enumerate(pos["L_scaled"].to_numpy()):
        c = cmap(0.15 + 0.8 * norm(np.clip(L_val, norm.vmin, norm.vmax)))
        for j in np.flatnonzero(cover[i]):
            rects.append(Rectangle((ticks[j], bottom[i, j]), 1, height[i, j]))
            cols.append(c)

    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES)
    ax.add_collection(PatchCollection(rects, facecolor=cols, edgecolor="white", linewidth=0.15))
    ax.step(np.r_[ticks, half], np.r_[recorded, recorded[-1]], where="post", color="black", lw=1.4)
    ax.axvline(price_tick, color="#222222", ls="--", lw=1.2)
    ax.set_xlim(-half, half)
    ax.set_ylim(0, 1.05 * np.nanmax(recorded))
    ax.set_xlabel("Tick from parity")
    ax.set_ylabel(r"Active liquidity $L$ ($10^{16}$)")
    ax.tick_params(direction="out")

    sm = plt.cm.ScalarMappable(norm=norm, cmap=mpl.colors.ListedColormap(cmap(np.linspace(0.15, 0.95, 256))))
    cax = fig.add_axes((AXES[0], 0.085, AXES[2], 0.022))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label(r"Liquidity of the position, $L$ ($10^{16}$)")
    fig.savefig(HERE / "liquidity_positions.png", dpi=300, transparent=True)
    plt.close(fig)


def plot_panel_c():
    d = pd.read_csv(HERE / "pool_gaps_2025q1.csv")
    t = pd.to_datetime(d["timestamp"], utc=True)

    fig = plt.figure(figsize=FIGSIZE)
    l, b, w, h = AXES
    gap = 0.025
    top = fig.add_axes((l, b + (h + gap) / 2, w, (h - gap) / 2))
    bot = fig.add_axes((l, b, w, (h - gap) / 2), sharex=top)
    top.tick_params(labelbottom=False)

    specs = (
        (top, d["price_gap_bp"], "Price gap (bp)", "#d62728", (-20, 20)),
        (bot, d["share_gap_pp"], "USDC-share gap (pp)", "#1f77b4", (-50, 50)),
    )
    for ax, y, lab, col, ylim in specs:
        ax.axhline(0, color="0.3", lw=0.8)
        ax.fill_between(t, 0, y, color=col, alpha=0.35, lw=0)
        ax.plot(t, y, color=col, lw=0.9)
        ax.set_ylabel(lab)
        ax.set_ylim(*ylim)
        ax.tick_params(direction="out")
    bot.xaxis.set_major_locator(mdates.MonthLocator())
    bot.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
    bot.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    bot.set_xlabel("2025")
    fig.savefig(HERE / "price_vs_composition.png", dpi=300, transparent=True)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size": 11.5, "axes.labelsize": 14, "axes.linewidth": 1.2})
    plot_panel_a()
    plot_panel_b()
    plot_panel_c()


if __name__ == "__main__":
    main()
