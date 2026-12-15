"""Redraw the Stage 10 and 11 summary figures from the published CSV tables."""

import argparse
from io import StringIO
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .check_results import SEEDS, paired, rows, values


def stage10():
    folds = sorted(rows("stage10/stats/folds.csv", subset="all"), key=lambda row: int(row["seed"]))
    paired(folds)
    observed = sum(int(row["n"]) for row in folds)
    return [
        ("Inverse curvature", values(folds, "error"), "#a34e34", "s"),
        ("Constant baseline", values(folds, "baseline"), "#236a88", "o"),
    ], observed


def stage11():
    series = []
    for method, label, color, marker in [
        ("adam", "Adam", "#236a88", "o"),
        ("double", "Double exchange update", "#a34e34", "s"),
        ("aug", "Replace half the markers", "#147b68", "^"),
    ]:
        events = sorted(rows("stage11/stats/events.csv", sigma=0.025, method=method),
                        key=lambda row: int(row["seed"]))
        paired(events)
        if any(row["crossed"] != "1" or row["censored"] != "0" for row in events):
            raise ValueError(f"Stage 11 {method}: some seeds lack an observed crossing")
        series.append((label, values(events, "first"), color, marker))
    return series


def plot(out, series, *, title, subtitle, x_label, seed_label, mean_format, note):
    mean_row = len(SEEDS) + 0.36
    y_positions = [*range(len(SEEDS)), mean_row]
    fig, ax = plt.subplots(figsize=(9.1, 4.45))
    fig.subplots_adjust(left=0.14, right=0.965, bottom=0.25, top=0.69)
    fig.text(0.06, 0.94, title, fontsize=16, weight="bold", va="top")
    fig.text(0.06, 0.855, subtitle, fontsize=10, color="#465d6b", va="top")

    ax.axhspan(mean_row - 0.4, mean_row + 0.4, color="#edf4f7", zorder=0)
    for y, points in zip(y_positions, zip(*(data + [mean(data)] for _, data, _, _ in series))):
        ax.hlines(y, min(points), max(points), color="#9aabb5", lw=1.4, zorder=2)

    for label, data, color, marker in series:
        ax.scatter([*data, mean(data)], y_positions, color=color, marker=marker,
                   label=label, s=61, edgecolor="white", linewidth=0.65, zorder=3)

    ax.set(yticks=y_positions, yticklabels=[*SEEDS, "Mean"], ylim=(mean_row + 0.58, -0.55),
           xlabel=x_label, ylabel=seed_label)
    ax.set_xlim(left=0)
    ax.grid(axis="x", color="#dce6eb", lw=0.8)
    ax.tick_params(axis="both", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=len(series), frameon=False,
              borderaxespad=0, handletextpad=0.35, columnspacing=1.35)

    averages = "  |  ".join(f"{label} {mean(data):{mean_format}}" for label, data, _, _ in series)
    fig.text(0.06, 0.096, f"Means: {averages}", fontsize=9, weight="bold")
    fig.text(0.06, 0.051, note, fontsize=9, color="#465d6b")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    # Matplotlib leaves padding at the end of SVG path lines.
    svg_text = "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n"
    out.with_suffix(".svg").write_text(svg_text, encoding="utf-8", newline="\n")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/core-figures"),
                        help="Output root for stage10/ and stage11/ (default: %(default)s)")
    args = parser.parse_args()
    folds, observed = stage10()
    events = stage11()
    with plt.rc_context({
        "font.size": 10, "text.color": "#213d4d", "axes.labelcolor": "#243d50",
        "axes.edgecolor": "#9aabb5", "axes.spines.right": False, "axes.spines.top": False,
        "svg.hashsalt": "navstudy-core-results", "svg.fonttype": "none",
    }):
        plot(args.out / "stage10/holdout_errors", folds,
             title="Stage 10  |  Can local curvature predict shortcut decay time?",
             subtitle="Leave one training seed out  ·  Curvature measured at update 100",
             x_label="Mean absolute log error (lower is better)", seed_label="Held-out seed",
             mean_format=".3f",
             note=f"{observed} models with observed decay events; each row pairs the same held-out models.")
        plot(args.out / "stage11/paired_thresholds", events,
             title="Stage 11  |  When does marker response cross the threshold?",
             subtitle="True feature scale 0.15  ·  Marker noise SD 0.025  ·  No L2  ·  192 inputs/update",
             x_label=r"First observed post-peak update with $S \leq 0.1$", seed_label="Training seed",
             mean_format=",.0f",
             note="All five seeds reached the marker-response threshold in all three groups.")
    print(f"Wrote two figures as PNG and SVG under {args.out}")


if __name__ == "__main__":
    main()
