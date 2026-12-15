"""Generate Figure 9 (Appendix D): Standardized ARIMA and GARCH(1,1) residual
QQ-plots against Gaussian and Student's t distributions.

Outputs (dpi=300, transparent background):
- autoarima_qq_standardized.png
- garch_qq_standardized.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats

HERE = Path(__file__).resolve().parent


def qqplot_standardized_square(ax, x, dist, t_params=None, zoom_central=0.995):
    x = np.sort(np.asarray(x, dtype=float))
    x = x[np.isfinite(x)]
    n = len(x)
    p = (np.arange(1, n + 1) - 0.5) / n
    if dist == stats.norm:
        q = stats.norm.ppf(p)
    else:
        if t_params is None:
            t_params = stats.t.fit(x, floc=0)
        q = stats.t.ppf(p, *t_params[:-2], loc=t_params[-2], scale=t_params[-1])

    ax.scatter(q, x, s=15, alpha=0.35, facecolor="grey", edgecolor="none")
    alpha = (1.0 - zoom_central) / 2.0
    lo = min(np.quantile(q, alpha), np.quantile(x, alpha))
    hi = max(np.quantile(q, 1 - alpha), np.quantile(x, 1 - alpha))
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", lw=1.5)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_box_aspect(1)
    ax.set_xlabel("Theoretical quantiles (standardized scale)")
    ax.set_ylabel("Empirical quantiles (standardized scale)")


def make_qq(x_std, outname):
    t_params = stats.t.fit(x_std, floc=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    qqplot_standardized_square(axes[0], x_std, stats.norm)
    qqplot_standardized_square(axes[1], x_std, stats.t, t_params=t_params)
    fig.savefig(HERE / outname, dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


def main():
    mpl.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })
    data = np.load(HERE / "standardized_residuals.npz", allow_pickle=False)
    make_qq(data["arima_z"], "autoarima_qq_standardized.png")
    make_qq(data["garch_z"], "garch_qq_standardized.png")


if __name__ == "__main__":
    main()
