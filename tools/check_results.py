"""Recompute key reported values from the archived per-model and per-seed tables."""

import csv
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [17, 31, 47, 61, 89]


def rows(relative, **filters):
    with (ROOT / "results" / relative).open(encoding="utf-8", newline="") as file:
        return [row for row in csv.DictReader(file)
                if all(row[key] == str(value) for key, value in filters.items())]


def values(records, metric):
    return [float(row[metric]) for row in records]


def compare(value, reported, digits):
    if round(value, digits) != reported:
        raise ValueError(f"Expected {reported}, got {value}")


def paired(records):
    seeds = sorted(float(row["seed"]) for row in records)
    if seeds != SEEDS:
        raise ValueError(f"Unexpected training seeds: {seeds}")


def main():
    folds = rows("stage10/stats/folds.csv", subset="all")
    paired(folds)
    errors, baselines = values(folds, "error"), values(folds, "baseline")
    observed = sum(int(row["n"]) for row in folds)
    if observed != 70 or any(base >= error for base, error in zip(baselines, errors)):
        raise ValueError("Unexpected Stage 10 holdout results")
    compare(mean(errors), 0.904, 3)
    compare(mean(baselines), 0.510, 3)
    print(f"Stage 10: {observed} observed events; errors {mean(errors):.3f} vs {mean(baselines):.3f}")

    for method, reported in [("adam", 1710), ("double", 1130), ("aug", 185)]:
        records = rows("stage11/stats/events.csv", sigma=0.025, method=method)
        paired(records)
        steps = values(records, "first")
        compare(mean(steps), reported, 0)
        print(f"Stage 11 {method}: {mean(steps):.0f} ± {stdev(steps):.0f} updates")
    for method in ("angle", "length"):
        records = rows("stage11/norm/results.csv", method=method)
        paired(records)
        compare(mean(values(records, "first")), 1430, 0)
    for method, reported in [("A", 1260), ("F", 165)]:
        records = rows("history/formal/stages/stage5/thresholds.csv", method=method)
        paired(records)
        compare(mean(values(records, "first_step")), reported, 0)

    for arm, reported, reported_sd, reverse in [
        ("G_low", .0736, .0209, 1.0), ("G_uniform", .0115, .0041, 1.0),
        ("F_low", .5678, .0229, 0.0), ("F_uniform", .0168, .0047, 1.0),
    ]:
        records = rows("stage12/stats/checks.csv", arm=arm, step=2600)
        paired(records)
        response = values(records, "S")
        compare(mean(response), reported, 4)
        compare(stdev(response), reported_sd, 4)
        if not math.isclose(mean(values(records, "reverse")), reverse):
            raise ValueError(f"Unexpected reversal rate for {arm}")
        print(f"Stage 12 {arm}: S = {mean(response):.4f} ± {stdev(response):.4f}; reversal = {reverse:.0%}")
    local = rows("stage12/stats/local.csv", arm="F_low", step=2600, point="both")
    paired(local)
    compare(mean(values(local, "full_rms")), .864, 3)
    compare(mean(values(local, "direct_rms")), 2.080, 3)
    compare(mean(values(local, "gain")), .416, 3)
    print("Stage 12 feedback: RMS 0.864 vs 2.080; mean of paired norm ratios 0.416")


if __name__ == "__main__":
    main()
