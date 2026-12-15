"""Plot Stage 0B from its saved raw data and scene-level summaries."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from .experiments import read_rows
from .plots import COLORS, save
from .stage0b import EXAMPLE_INDICES, POLICIES, POLICY_LABELS, RANGE_NAMES
from .world import DEFAULT


RANGE_LABELS = ("Short [.15, .80]", "Default [.26, 1.12]", "Long [.50, 1.50]")
STYLE = ("-", "--", "-.", "-", "--")


def default_curves(rows, out, n):
    filtered = [r for r in rows if r["distance_range"] == "default" and r["distance_bin"] == "all"]
    for field, label, filename in (
        ("success", "Cumulative success", "01_default_success"),
        ("mean_remaining_distance", "Mean remaining distance", "02_default_distance"),
    ):
        fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
        for j, policy in enumerate(POLICIES):
            series = [r for r in filtered if r["policy"] == policy]
            t = [int(r["step"]) for r in series]
            y = [float(r[field]) for r in series]
            ax.plot(t, y, color=COLORS[j], ls=STYLE[j], lw=2, label=POLICY_LABELS[policy])
            if field == "success":
                ax.fill_between(t, [float(r["wilson_low"]) for r in series],
                                [float(r["wilson_high"]) for r in series],
                                color=COLORS[j], alpha=.14, linewidth=0)
        ax.set(xlabel="Navigation step", ylabel=label, xlim=(0, 15), xticks=(0, 5, 10, 15),
               title=f"Default distance range | {n:,} paired scenes")
        ax.legend(loc="best", frameon=False, fontsize=9)
        if field == "success":
            ax.set_ylim(-.025, 1.04)
            ax.text(.01, .98, "Bands: pointwise 95% Wilson intervals",
                    transform=ax.transAxes, ha="left", va="top", color=".35", fontsize=8)
        save(fig, out, filename)
        plt.close(fig)


def range_success(summary, out, n):
    values = {(r["distance_range"], r["policy"]): r for r in summary
              if r["distance_bin"] == "all" and r["step"] == "15"}
    fig, ax = plt.subplots(figsize=(9.3, 4.8), layout="constrained")
    width = .155
    for j, policy in enumerate(POLICIES):
        rows = [values[(name, policy)] for name in RANGE_NAMES]
        y = np.array([float(r["success"]) for r in rows])
        low = np.array([float(r["wilson_low"]) for r in rows])
        high = np.array([float(r["wilson_high"]) for r in rows])
        x = np.arange(len(y)) + width * (j - 2)
        ax.bar(x, y, width=width*.94, color=COLORS[j], label=POLICY_LABELS[policy],
               yerr=np.maximum(0., [y-low, high-y]), capsize=2)
        for i, val in enumerate(y):
            ax.text(x[i], min(val+.032, 1.052), f"{val:.1%}", ha="center", fontsize=7, color=".25")
    ax.set(xticks=np.arange(3), xticklabels=RANGE_LABELS, ylabel="Success by step 15",
           ylim=(0, 1.19), title=f"Distance range comparison | {n:,} paired scenes per range")
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8)
    save(fig, out, "03_success_by_range")
    plt.close(fig)


def arrival_and_examples(root, out, n):
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    for i, name in enumerate(RANGE_NAMES):
        with np.load(root / "raw" / f"{name}.npz") as raw:
            arrival = raw["arrival"][POLICIES.index("expert")]
        steps = np.arange(1, DEFAULT.test_horizon+1)
        frequencies = np.array([(arrival == s).mean() for s in steps])
        censored = int((arrival == 0).sum())
        ax.plot(steps, frequencies, label=f"{RANGE_LABELS[i]} | censored: {censored}",
                color=COLORS[i], ls=STYLE[i], marker="o", ms=3.5)
    ax.set(xlabel="First arrival step", ylabel="Fraction of all scenes",
           xticks=(1, 3, 5, 7, 9, 11, 13, 15),
           title=f"Expert first-arrival distribution | {n:,} scenes per range")
    ax.legend(frameon=False)
    save(fig, out, "04_expert_arrival")
    plt.close(fig)

    fig, axes = plt.subplots(1, len(EXAMPLE_INDICES), figsize=(13.4, 4.5), layout="constrained",
                             sharex=True, sharey=True)
    with np.load(root / "raw" / "default.npz") as raw:
        trajectories = raw["positions"]
        starts = raw["start"]
        goals = raw["goal"]
        reached = raw["arrival"]
        radius = raw["initial_radius"]
    for ax, index in zip(axes, EXAMPLE_INDICES):
        goal = goals[index]
        ax.add_patch(Circle((0., 0.), DEFAULT.success_radius, fc="none", ec=".45", ls=":", lw=1.1))
        ax.scatter(*((starts[index]-goal).tolist()), marker="s", facecolor="white", edgecolor=".25", zorder=6)
        ax.scatter(0, 0, marker="+", s=40, c=".22", zorder=7)
        for j, policy in enumerate(POLICIES):
            stop = reached[j, index] or DEFAULT.test_horizon
            pos = trajectories[j, :stop+1, index] - goal
            ax.plot(*pos.T, color=COLORS[j], label=POLICY_LABELS[policy], ls=STYLE[j],
                    marker=".", ms=3., lw=1.8)
            ax.scatter(*pos[-1], color=COLORS[j], marker="x", s=24, zorder=8)
        ax.set(title=f"Scene {index} | r={radius[index]:.3f}",
               xlabel="x relative to goal", aspect="equal")
    axes[0].set_ylabel("y relative to goal")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("Default range | scene indices 0–2 fixed before simulation")
    save(fig, out, "05_paired_trajectories")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = read_rows(args.results / "summary.csv")
    curves = read_rows(args.results / "curves.csv")
    n = int(next(r["n"] for r in summary if r["distance_bin"] == "all"))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    default_curves(curves, args.out, n)
    range_success(summary, args.out, n)
    arrival_and_examples(args.results, args.out, n)


if __name__ == "__main__":
    main()

