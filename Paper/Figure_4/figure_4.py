"""Generate Figure 4: Horizon-averaged calibration diagnostics (PIT ECDF,
VaR calibration, and ES severity) for SCQF over six training seeds.

Output (dpi=300, transparent background):
- PIT_VAR_ES_calibration_seeds.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    df = pd.read_csv(HERE / "pit_var_es_seed_bands.csv")
    seed_cols = [c for c in df.columns if c.startswith("seed_")]
    S = len(seed_cols)
    band = f"95% joint seed-and-time bootstrap ({S} seeds, 48h blocks)"

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    pit = df[df["statistic"].eq("pit_ecdf")].sort_values("x")
    ax[0].plot(pit["x"], pit["x"], "k--", lw=1.5, label="Uniform")
    for c in seed_cols:
        ax[0].plot(pit["x"], pit[c], color="tab:blue", lw=0.6, alpha=0.5)
    ax[0].plot(pit["x"], pit["mean"], color="tab:blue", lw=2.5, label="Empirical PIT (seed mean)")
    ax[0].fill_between(pit["x"], pit["ci95_low"], pit["ci95_high"], color="tab:blue", alpha=0.18, label=band)
    ax[0].plot([], [], color="tab:blue", lw=0.6, alpha=0.5, label="Individual seeds")
    ax[0].set(xlabel="PIT value", ylabel="Empirical CDF", title="PIT ECDF")
    ax[0].legend(frameon=False, fontsize=8, loc="upper left")

    alphas = df[df["statistic"].eq("lower_coverage")].sort_values("x")["x"].to_numpy()
    ax[1].plot(alphas, alphas, "k--", label="Nominal")
    for side, mk, col, lab in (("lower", "o", "tab:blue", "Lower"), ("upper", "s", "tab:red", "Upper")):
        sub = df[df["statistic"].eq(f"{side}_coverage")].sort_values("x")
        for c in seed_cols:
            ax[1].plot(sub["x"], sub[c], "-", color=col, lw=0.6, alpha=0.5)
        ax[1].plot(sub["x"], sub["mean"], mk + "-", color=col, label=lab)
        ax[1].fill_between(sub["x"], sub["ci95_low"], sub["ci95_high"], color=col, alpha=0.18)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set(xlabel=r"Nominal tail level $\alpha$", ylabel="Empirical exceedance rate", title="VaR calibration")
    ax[1].legend(frameon=False, fontsize=8)

    for side, mk, c, pc, lab in (("lower", "o", "tab:blue", "tab:cyan", "Lower"),
                                 ("upper", "s", "tab:red", "tab:orange", "Upper")):
        for key, ls, sl, col in (("realized_es", "-", "realized", c), ("predicted_es", "--", "forecast ES", pc)):
            sub = df[df["statistic"].eq(f"{side}_{key}")].sort_values("x")
            ax[2].plot(sub["x"], sub["mean"], mk + ls, color=col, label=f"{lab} {sl}")
            ax[2].fill_between(sub["x"], sub["ci95_low"], sub["ci95_high"], color=col, alpha=0.12)
    ax[2].set_xscale("log")
    ax[2].set(xlabel=r"Nominal tail level $\alpha$", ylabel="Tail conditional mean", title="ES severity")
    ax[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(HERE / "PIT_VAR_ES_calibration_seeds.png", dpi=300, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
