"""Stage 0B protocol and archived expert regression tests."""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from navstudy.experiments import read_rows
from navstudy.stage0 import RANGES
from navstudy.stage0b import (CHECKPOINTS, POLICIES, RNG_SEEDS, SCENE_COUNT, random_streams,
                              rollout, summaries, wilson)
from navstudy.world import DEFAULT, scenarios, transition


PROJECT = Path(__file__).resolve().parents[1]


class Stage0BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = scenarios(128, RNG_SEEDS["scenes"], DEFAULT)
        cls.draws = random_streams(len(cls.scene.start), DEFAULT.test_horizon)
        cls.trajectories = {p: rollout(cls.scene, DEFAULT, p, cls.draws) for p in POLICIES}

    def test_all_strategies_start_at_same_positions_and_bound_actions(self):
        for policy, (positions, actions, _) in self.trajectories.items():
            with self.subTest(policy=policy):
                np.testing.assert_array_equal(positions[0], self.scene.start)
                self.assertTrue(np.isfinite(actions).all())
                self.assertTrue((np.abs(actions) <= 1.).all())

    def test_fixed_actions_are_constant_and_goal_open_loop_points_at_goal(self):
        for policy in ("random_fixed", "goal_open"):
            actions = self.trajectories[policy][1]
            np.testing.assert_array_equal(actions, np.broadcast_to(actions[0], actions.shape))
            np.testing.assert_allclose(np.linalg.norm(actions[0], axis=-1), 1., atol=1e-7)
        expected = self.scene.goal - self.scene.start
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        np.testing.assert_allclose(self.trajectories["goal_open"][1][0], expected)
        self.assertTrue(np.any(np.diff(self.trajectories["random"][1], axis=0) != 0))

    def test_freeze_earliest_hit_and_true_transition(self):
        for policy, (positions, actions, reached) in self.trajectories.items():
            with self.subTest(policy=policy):
                d = np.linalg.norm(positions - self.scene.goal, axis=-1)
                entered = d[1:] <= DEFAULT.success_radius
                expected = np.where(entered.any(axis=0), entered.argmax(axis=0) + 1, 0)
                np.testing.assert_array_equal(reached, expected)
                for t in range(DEFAULT.test_horizon):
                    active = (reached == 0) | (reached > t)
                    np.testing.assert_array_equal(positions[t+1, ~active], positions[t, ~active])
                    np.testing.assert_array_equal(positions[t+1, active], transition(
                        positions[t, active], actions[t, active], DEFAULT))
                    if policy == "goal_open":
                        np.testing.assert_allclose(d[t+1, active],
                            np.abs(d[0, active] - DEFAULT.step_size * (t+1)), atol=1e-6)
                hits = [(reached[(reached > 0) & (reached <= t)]).size for t in range(16)]
                self.assertTrue(np.all(np.diff(hits) >= 0))

    def test_seeds_reproduce_actions_and_shared_radial_draws(self):
        set_again = random_streams(len(self.scene.start), DEFAULT.test_horizon)
        for key in self.draws:
            np.testing.assert_array_equal(set_again[key], self.draws[key])
        for policy, expected in self.trajectories.items():
            for a, b in zip(expected, rollout(self.scene, DEFAULT, policy, set_again)):
                np.testing.assert_array_equal(a, b)
        baseline = (self.scene.goal-self.scene.start).astype(float)
        distance = np.linalg.norm(baseline, axis=1)
        u = (distance-.26)/(1.12-.26)
        direction = baseline / distance[:, None]
        for lo, hi in RANGES:
            candidate = scenarios(len(u), RNG_SEEDS["scenes"],
                                  replace(DEFAULT, initial_distance_range=(lo, hi)))
            np.testing.assert_array_equal(candidate.goal, self.scene.goal)
            np.testing.assert_allclose(candidate.goal-candidate.start,
                                       (lo+(hi-lo)*u)[:, None]*direction, atol=3e-7)

    def test_censoring_quantiles_and_wilson_boundaries(self):
        reached = np.array([2, 0, 12], dtype=int)
        radii = np.array([.3,.31,.32])
        distance = np.repeat(np.array([[.01,.8,.02]]), 16, axis=0)
        curves, endpoints = summaries("default", "expert", radii, distance, reached)
        chosen = {r["step"]: r for r in endpoints if r["distance_bin"] == "all"}
        self.assertEqual(chosen[5]["median_arrival"], 2.)
        self.assertEqual(chosen[15]["median_arrival"], 7.)
        self.assertEqual(chosen[15]["unreached"], 1)
        self.assertEqual(chosen[15]["failed_distance"], .8)
        self.assertEqual(next(r for r in curves if r["distance_bin"] == "far")["n"], 0)
        self.assertAlmostEqual(wilson(0,10000)[0], 0.)
        self.assertAlmostEqual(wilson(10000,10000)[1], 1.)
        self.assertAlmostEqual(wilson(50,100)[0], 1-wilson(50,100)[1])

    def test_expert_reproduces_archived_default_scenarios_and_stage0(self):
        archive = PROJECT / "results" / "stage0"
        scene = scenarios(SCENE_COUNT, RNG_SEEDS["scenes"], DEFAULT)
        draws = random_streams(SCENE_COUNT, DEFAULT.test_horizon)
        positions, _, reached = rollout(scene, DEFAULT, "expert", draws)
        rows = [r for r in read_rows(archive / "summary.csv")
                if r["family"] == "shape" and r["level"] == "radius" and int(r["horizon"]) in CHECKPOINTS]
        fit, = {r["fit"] for r in rows}
        with np.load(archive / "scenarios" / f"{fit}.npz") as raw_scene:
            np.testing.assert_array_equal(scene.start, raw_scene["start"])
            np.testing.assert_array_equal(scene.goal, raw_scene["goal"])
        distance = np.linalg.norm(positions - scene.goal, axis=-1)
        with np.load(archive / "raw" / f"{fit}.npz") as previous:
            np.testing.assert_array_equal(reached, np.where(previous["arrival"] <= 15, previous["arrival"], 0))
            for t in CHECKPOINTS:
                np.testing.assert_array_equal(distance[t], previous[f"distance_{t}"])
        radii = np.linalg.norm(scene.start - scene.goal, axis=1)
        _, current = summaries("default", "expert", radii, distance, reached)
        index = {(r["step"], r["distance_bin"]): r for r in current}
        self.assertEqual(len(rows), len(index))
        fields = ("n","success","unreached","q10_arrival","median_arrival","q90_arrival",
                  "final_distance","failed_distance")
        for old in rows:
            new = index[(int(old["horizon"]), old["bin"])]
            for field in fields:
                self.assertEqual(new[field], float(old[field]) if old[field] else "")


if __name__ == "__main__":
    unittest.main()

