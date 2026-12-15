"""Coordinate transformations, channel updates, and linear mechanism checks."""

import numpy as np
import torch

from .policy import Policy


def affine(training, c, transform):
    gain = torch.ones(training.shape[1])
    shift = torch.zeros_like(gain)
    gain[:2] = 1. if transform == "restore" else c
    if transform == "standardize":
        sensor = training[:, :4] * gain[:4]
        scale = sensor.std(0, unbiased=False).clamp_min(1e-8)
        gain[:4] /= scale
        shift[:4] = -sensor.mean(0) / scale
    return gain, shift


def initial_model(spec, training, seed):
    torch.manual_seed(seed)
    model = Policy(training.shape[1], spec.architecture)
    gain, shift = affine(training, spec.c, spec.transform)
    model.gain.copy_(gain)
    model.shift.copy_(shift)
    if spec.matched:
        with torch.no_grad():
            model.net[0].weight[:, :2].div_(spec.c)
    return model


def adam_update(optimizer, model, spec):
    if not spec.channel_lr:
        optimizer.step()
        return
    block = model.net[0].weight[:, :2]
    saved = block.detach().clone()
    optimizer.step()
    with torch.no_grad():
        block.copy_(saved + (block - saved) / spec.c)


def ridge_solution(c, lam, sigma, compensated, rho=1.):
    cov = np.array([[1., rho], [rho, rho*rho + sigma*sigma]])
    penalty = np.diag([1. if compensated else 1/(c*c), 1.])
    return np.linalg.solve(cov + lam * penalty, [1., rho])


def linear_sgd(seed, steps=150):
    rng = np.random.default_rng(seed)
    true, eps = rng.normal(size=(2, 512))
    x = np.column_stack((true, true + .025 * eps))
    cases = (("normal", 1., False, False), ("low", .15, False, False),
             ("matched", .15, True, False), ("channel", .15, False, True),
             ("matched_channel", .15, True, True))
    weights = {name: np.array([.18 / c if match else .18, -.13]) for name,c,match,_ in cases}
    for step in range(steps+1):
        ids = rng.integers(0, len(x), 64)
        ref = x @ weights["normal"]
        for name, c, _, compensate in cases:
            coordinates = np.array([c, 1.])
            design = x * coordinates
            w = weights[name]
            g = design[ids].T @ (design[ids] @ w - true[ids]) / len(ids)
            yield dict(seed=seed, step=step, method=name, w_x=w[0], v_x=c*w[0], w_z=w[1],
                       g_x=g[0], g_z=g[1], effective_g_x=g[0]/c,
                       output_rmse=float(np.mean((design @ w-ref)**2)**.5))
            weights[name] = w - .035 * g * [1/(c*c) if compensate else 1, 1]
