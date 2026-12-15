"""Marker-only interventions with a separate random generator."""

import torch

from .world import MARKER_NOISE


def replace_marker(observations, indices, rng):
    copy = observations.clone()
    shape = (len(indices), 2)
    copy[indices, 2:4] = (2 * torch.rand(shape, generator=rng) - 1
                          + MARKER_NOISE * torch.randn(shape, generator=rng))
    return copy
