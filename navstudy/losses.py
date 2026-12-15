"""Likelihood of bounded actions and explicit mechanism penalties."""

import math

import torch
from torch.nn import functional as F


def nll(params, action):
    mu, log_std = params
    latent = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
    jac = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    return (.5 * ((latent - mu) * (-log_std).exp()).square()
            + log_std + .5 * math.log(2 * math.pi) + jac).sum(-1)


def kl(left, right):
    p, s = left
    q, t = right
    return (t - s + .5 * ((2 * (s - t)).exp() + ((p - q) * (-t).exp()).square() - 1)).sum(-1)


def jacobian(output, inputs, *, training=False):
    return torch.stack([torch.autograd.grad(y.sum(), inputs, create_graph=training,
                                          retain_graph=training or i+1 < output.shape[1])[0]
                        for i, y in enumerate(output.unbind(1))], dim=1)


def l2(model, c, compensated):
    norm = sum(p.square().sum() for p in model.parameters())
    if compensated:
        norm = norm + (c*c - 1) * sum(w[:, :2].square().sum() for w in model.first_weights())
    return norm
