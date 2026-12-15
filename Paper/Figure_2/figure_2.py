"""Generate Figure 2: Trading flows and swap-size curves in Uniswap V3.

Outputs (dpi=300, transparent background):
- net_swap_flows.png    (panel a: 24h trailing mean net USDC sold, Jan-Mar 2025)
- swap_size_curves.png  (panel b: cumulative swap size to move price m=1..50 ticks)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BUY_USDC, BUY_USDT = "cornflowerblue", "mediumaquamarine"
FIGSIZE, AXES = (7, 5.0), (0.17, 0.24, 0.79, 0.73)
DOLLARS = EngFormatter(unit="", places=0, sep="")


def legend_below(fig, handles, labels):
    fig.legend(handles, labels, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.565, -0.01))


def plot_flows():
    d = pd.read_csv(HERE / "net_swap_flows_2025q1.csv")
    t = pd.to_datetime(d["timestamp"], utc=True)
    ma = d["net_usdc_ma24"]

    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES)
    a = ax.fill_between(t, 0, ma.clip(lower=0), color=BUY_USDT, lw=0)
    b = ax.fill_between(t, 0, ma.clip(upper=0), color=BUY_USDC, lw=0)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.yaxis.set_major_formatter(DOLLARS)
    ax.set_ylabel("Net USDC sold to the pool ($ per hour)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlabel("2025")
    ax.tick_params(direction="out")
    legend_below(fig, [b, a], ["Net USDC bought", "Net USDT bought"])
    fig.savefig(HERE / "net_swap_flows.png", dpi=300, transparent=True)
    plt.close(fig)


def plot_swap_sizes(k_max=50):
    snap = pd.read_csv(HERE / "liquidity_snapshot_20260406.csv")
    k = int(snap["poolTick"].iloc[0])
    L = snap.set_index("tickLower")["active_liquidity_L"].astype(float)
    s = lambda t: 1.0001 ** (t / 2)
    up = np.cumsum([L.get(t, 0.0) * (s(t + 1) - s(t)) for t in range(k, k + k_max)]) / 1e6
    dn = np.cumsum([L.get(t, 0.0) * (1 / s(t) - 1 / s(t + 1)) for t in range(k - 1, k - k_max - 1, -1)]) / 1e6
    m = np.arange(1, k_max + 1)

    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_axes(AXES)
    a = ax.bar(k + m, up, width=0.8, color=BUY_USDC)
    b = ax.bar(k - m, dn, width=0.8, color=BUY_USDT)
    ax.axvline(k, color="#222222", ls="--", lw=1.2)
    ax.yaxis.set_major_formatter(DOLLARS)
    ax.set_ylabel("Swap size ($)")
    ax.set_xlabel("Tick from parity reached by the swap")
    ax.set_xlim(k - k_max - 1, k + k_max + 1)
    ax.tick_params(direction="out")
    legend_below(fig, [a, b], ["Buy USDC", "Buy USDT"])
    fig.savefig(HERE / "swap_size_curves.png", dpi=300, transparent=True)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.size": 11.5, "axes.labelsize": 14, "axes.linewidth": 1.2})
    plot_flows()
    plot_swap_sizes()


if __name__ == "__main__":
    main()
