"""Two-dimensional navigation and explicit marker interventions."""

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

STEP = .2
HORIZON = 15
RADIUS = .075
MARKER_NOISE = .025


@dataclass(frozen=True)
class EnvironmentConfig:
    expert_gain: float = 2.15
    expert_noise: float = .1
    step_size: float = STEP
    train_horizon: int = HORIZON
    test_horizon: int = HORIZON
    success_radius: float = RADIUS
    marker_noise: float = MARKER_NOISE
    initial_distance_distribution: str = "radius"
    initial_distance_range: tuple[float, float] = (.26, 1.12)
    gaussian_mean: float = .69
    gaussian_std: float = .45


DEFAULT = EnvironmentConfig()


@dataclass
class Scenarios:
    start: np.ndarray
    goal: np.ndarray
    jitter: np.ndarray
    distractor: np.ndarray


def sample_radius(u, config):
    lo, hi = config.initial_distance_range
    if config.initial_distance_distribution == "radius":
        return lo + (hi-lo)*u
    if config.initial_distance_distribution == "area":
        return np.sqrt(lo*lo + (hi*hi-lo*lo)*u)
    if config.initial_distance_distribution == "gaussian":
        gaussian = NormalDist(config.gaussian_mean,config.gaussian_std)
        q = gaussian.cdf(lo) + u*(gaussian.cdf(hi)-gaussian.cdf(lo))
        return np.fromiter(map(gaussian.inv_cdf,q.flat),float,count=q.size).reshape(q.shape)
    raise ValueError(f"Unknown radial distribution: {config.initial_distance_distribution}")


def extend(scene, horizon, seed):
    """Keep the archived prefix exactly, and use a separate stream for the tail."""
    prefix = len(scene.jitter)
    if horizon <= prefix:
        return Scenarios(scene.start,scene.goal,scene.jitter[:horizon],scene.distractor[:horizon])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 41321]))
    # Fixed per-step interleaving keeps the tail itself prefix consistent.
    tail = [(rng.normal(size=scene.start.shape),rng.uniform(-1,1,scene.start.shape))
            for _ in range(horizon-prefix)]
    jitter, distractor = (np.asarray(x,dtype=np.float32) for x in zip(*tail))
    return Scenarios(scene.start,scene.goal,np.concatenate((scene.jitter,jitter)),
                     np.concatenate((scene.distractor,distractor)))


def scenarios(n, seed, config=DEFAULT, *, horizon=None):
    rng = np.random.default_rng(seed)
    goal = rng.uniform(-.7, .7, (n, 2))
    angle = rng.uniform(-np.pi, np.pi, n)
    radius = sample_radius(rng.random((n,1)),config)
    start = goal - radius * np.column_stack((np.cos(angle), np.sin(angle)))
    shape = (HORIZON, n, 2)
    scene = Scenarios(*(z.astype(np.float32) for z in (start, goal, rng.normal(size=shape),
                                                      rng.uniform(-1, 1, shape))))
    return extend(scene, config.test_horizon if horizon is None else horizon, seed)


def transition(position, action, config=DEFAULT):
    return position + config.step_size * np.clip(action, -1, 1)


def observe(delta, jitter, distractor, *, rho=1., c=1., noise=MARKER_NOISE,
            rotate=False, gain=1.):
    heading = np.stack((-delta[..., 1], delta[..., 0]), axis=-1) if rotate else delta
    marker = rho * gain * heading + (1 - abs(rho)) * distractor + noise * jitter
    signal = c * delta
    return np.concatenate((signal, marker), axis=-1).astype(np.float32, copy=False)
