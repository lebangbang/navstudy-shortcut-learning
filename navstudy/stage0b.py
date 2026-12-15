"""Evaluate five scripted controllers in the archived Stage 0 navigation task."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .data import expert_action
from .experiments import dump, write_rows
from .stage0 import RANGES, SEED, summarize_horizon
from .world import DEFAULT, scenarios, transition


RANGE_NAMES = ("short", "default", "long")
POLICIES = ("random", "random_fixed", "goal_open", "feedback", "expert")
SCENE_COUNT = 10_000
CHECKPOINTS = (5, 10, 15)
EXAMPLE_INDICES = (0, 1, 2)
RNG_SEEDS = {"scenes": SEED, "expert": SEED + 1, "random": SEED + 2,
             "random_fixed": SEED + 3}
POLICY_LABELS = {
    "random": "Random", "random_fixed": "Random fixed",
    "goal_open": "Goal-directed open loop", "feedback": "Deterministic feedback",
    "expert": "Expert",
}


def random_streams(n, steps):
    """Return common exogenous draws used for all three distance bands."""
    return {
        "random": np.random.default_rng(RNG_SEEDS["random"]).uniform(-1, 1, (steps, n, 2)),
        "random_fixed": np.random.default_rng(RNG_SEEDS["random_fixed"]).uniform(-np.pi, np.pi, n),
        "expert": np.random.default_rng(RNG_SEEDS["expert"]).normal(size=(steps, n, 2)),
    }


def rollout(scene, config, policy, draws):
    """Retain proposed actions, including after hits, and actual frozen positions."""
    steps = config.test_horizon
    pos = scene.start.copy()
    positions = np.empty((steps + 1, *pos.shape), dtype=pos.dtype)
    actions = np.empty_like(positions[1:])
    reached = np.zeros(len(pos), dtype=np.int16)
    positions[0] = pos

    if policy == "random_fixed":
        phi = draws[policy]
        fixed = np.column_stack((np.cos(phi), np.sin(phi)))
    elif policy == "goal_open":
        instruction = scene.goal - pos
        length = np.linalg.norm(instruction, axis=1, keepdims=True)
        fixed = np.divide(instruction, length, out=np.zeros_like(instruction), where=length > 0)
    elif policy == "feedback":
        clean_config = replace(config, expert_noise=0.)
        zero = np.zeros_like(pos)
    elif policy not in ("random", "expert"):
        raise ValueError(f"Unknown policy {policy!r}")

    for t in range(steps):
        if policy == "random":
            action = draws[policy][t]
        elif policy == "expert":
            action = expert_action(scene.goal - pos, draws[policy][t], config)
        elif policy == "feedback":
            action = expert_action(scene.goal - pos, zero, clean_config)
        else:
            action = fixed
        action = np.asarray(action, dtype=pos.dtype)
        actions[t] = action
        active = reached == 0
        pos[active] = transition(pos[active], action[active], config)
        distance = np.linalg.norm(scene.goal - pos, axis=1)
        reached[active & (distance <= config.success_radius)] = t + 1
        positions[t + 1] = pos
    return positions, actions, reached


def wilson(hits, n):
    """Two-sided nominal 95% interval for a binomial proportion."""
    if not n:
        return "", ""
    z = 1.959963984540054
    p = hits / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0., center - half), min(1., center + half)


def summaries(range_name, policy, radius, distance, reached):
    bins = {"all": np.ones(len(radius), dtype=bool), "near": radius < .5,
            "middle": (.5 <= radius) & (radius < .85), "far": radius >= .85}
    curves, endpoints = [], []
    for label, chosen in bins.items():
        n = int(chosen.sum())
        info = dict(distance_range=range_name, policy=policy, distance_bin=label, n=n)
        for step, d_t in enumerate(distance):
            hits = int(((reached > 0) & (reached <= step) & chosen).sum())
            low, high = wilson(hits, n)
            if step in CHECKPOINTS:
                measures = summarize_horizon(reached, d_t, step, chosen) if n else dict(
                    n=0, success="", unreached=0, q10_arrival="", median_arrival="", q90_arrival="",
                    final_distance="", failed_distance="")
                endpoints.append(dict(**info, step=step, hits=hits, wilson_low=low,
                                      wilson_high=high, **{k: v for k, v in measures.items() if k != "n"}))
            curves.append(dict(**info, step=step, hits=hits, success=hits / n if n else "",
                               mean_remaining_distance=float(d_t[chosen].mean()) if n else "",
                               wilson_low=low, wilson_high=high))
    return curves, endpoints


def paired_counts(range_name, reached, checkpoints):
    pairs = (("random", "feedback"), ("random_fixed", "goal_open"),
             ("goal_open", "feedback"), ("feedback", "expert"))
    for first, second in pairs:
        for step in checkpoints:
            a = (reached[first] > 0) & (reached[first] <= step)
            b = (reached[second] > 0) & (reached[second] <= step)
            b_only = int((~a & b).sum())
            a_only = int((a & ~b).sum())
            yield dict(distance_range=range_name, step=step, baseline=first, comparison=second,
                       n=len(a), both=int((a & b).sum()), baseline_only=a_only,
                       comparison_only=b_only, neither=int((~a & ~b).sum()),
                       paired_success_difference=(b_only - a_only) / len(a))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "raw"
    raw.mkdir()
    n = SCENE_COUNT
    draws = random_streams(n, DEFAULT.test_horizon)
    curves, endpoints, paired = [], [], []
    counts = []
    for name, bounds in zip(RANGE_NAMES, RANGES):
        config = replace(DEFAULT, initial_distance_range=bounds)
        scene = scenarios(n, RNG_SEEDS["scenes"], config)
        radius = np.linalg.norm(scene.goal - scene.start, axis=1)
        counts.append(dict(distance_range=name, n=n, near=int((radius < .5).sum()),
                           middle=int(((radius >= .5) & (radius < .85)).sum()),
                           far=int((radius >= .85).sum())))
        reached_by_policy = {}
        stacked = {"positions": [], "actions": [], "arrival": [], "distance": []}
        for policy in POLICIES:
            positions, actions, reached = rollout(scene, config, policy, draws)
            distance = np.linalg.norm(scene.goal - positions, axis=-1)
            reached_by_policy[policy] = reached
            time_rows, endpoint_rows = summaries(name, policy, radius, distance, reached)
            curves.extend(time_rows)
            endpoints.extend(endpoint_rows)
            for key, value in zip(stacked, (positions, actions, reached, distance)):
                stacked[key].append(value)
        np.savez_compressed(raw / f"{name}.npz", start=scene.start, goal=scene.goal,
                            initial_radius=radius, policies=np.array(POLICIES),
                            **{key: np.asarray(value) for key, value in stacked.items()})
        paired.extend(paired_counts(name, reached_by_policy, CHECKPOINTS))
        print(f"{name}: {n} scenarios across {len(POLICIES)} policies", flush=True)
    for name, rows in (("curves", curves), ("summary", endpoints), ("distance_counts", counts),
                       ("paired_success", paired)):
        write_rows(out / f"{name}.csv", rows)
    dump(out / "configuration.json", dict(
        stage="0B", n_per_range=n, policy_names=POLICIES,
        environment=asdict(DEFAULT), ranges=dict(zip(RANGE_NAMES, RANGES)),
        checkpoints=CHECKPOINTS, scenario_seed=RNG_SEEDS["scenes"], random_seeds=RNG_SEEDS,
        common_random_numbers="Same underlying uniforms and directions, policy innovations and goals across ranges.",
        trajectory_examples={"range": "default", "zero_based_indices": EXAMPLE_INDICES,
                             "rule": "First three scene indices, fixed before simulation."},
        arrival_zero="No observed hit by step 15 (right censored).",
        raw_actions="Controller proposals, including inactive states; after first hit positions are frozen.",
        wilson="Two-sided marginal 95% Wilson interval, one Bernoulli outcome per scenario.",
        numpy=np.__version__))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)


if __name__ == "__main__":
    main()

