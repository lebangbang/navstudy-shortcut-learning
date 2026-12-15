"""Fixed expert actions before training."""

from dataclasses import dataclass

import numpy as np

from .world import DEFAULT, observe, scenarios, transition


@dataclass
class Dataset:
    obs: np.ndarray
    action: np.ndarray
    episode: np.ndarray
    step: np.ndarray

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    def subset(self, indices):
        return Dataset(*(a[indices] for a in vars(self).values()))


def expert_action(delta, innovation, config=DEFAULT):
    noise = (config.expert_noise*innovation).astype(delta.dtype,copy=False)
    return np.tanh(config.expert_gain*delta + noise)


def expert_log(n, seed, config=DEFAULT):
    scene = scenarios(n, seed, config, horizon=config.train_horizon)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 712]))
    pos = scene.start.copy()
    active = np.ones(n, dtype=bool)
    rows = []
    for t in range(config.train_horizon):
        delta = scene.goal - pos
        obs = observe(delta, scene.jitter[t], scene.distractor[t], noise=config.marker_noise)
        # Draw in float64 as before, scale before casting to preserve the old stream.
        actions = expert_action(delta, rng.normal(size=delta.shape), config)
        ids = np.flatnonzero(active)
        rows.append((obs[ids], actions[ids], ids, np.full(len(ids), t)))
        pos[ids] = transition(pos[ids], actions[ids], config)
        active &= np.linalg.norm(scene.goal-pos, axis=1) > config.success_radius
        if not active.any():
            break
    return Dataset(*(np.concatenate(parts) for parts in zip(*rows)))
