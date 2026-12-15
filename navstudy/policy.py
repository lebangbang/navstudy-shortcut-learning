"""Tanh-pushed diagonal Gaussians for a four-dimensional observation."""

import torch
from torch import nn


def mlp(dim, width):
    return nn.Sequential(nn.Linear(dim, width), nn.Tanh(), nn.Linear(width, width),
                         nn.Tanh(), nn.Linear(width, 4))


class Policy(nn.Module):
    def __init__(self, dim=4, architecture="shared", width=48):
        super().__init__()
        if dim != 4 or architecture not in ("shared","oracle"):
            raise ValueError("Expected four inputs and a shared or oracle policy.")
        self.architecture = architecture
        self.register_buffer("gain", torch.ones(dim))
        self.register_buffer("shift", torch.zeros(dim))
        self.net = mlp(dim, width)

    def predict_network(self, encoded):
        x = encoded
        if self.architecture == "oracle":
            x = torch.cat((x[:, :2],torch.zeros_like(x[:, 2:4])),dim=-1)
        output = self.net(x)
        mu, spread = output.chunk(2, dim=-1)
        return mu, -1.6 + 1.55 * spread.tanh()

    def forward(self, physical):
        return self.predict_network(physical * self.gain + self.shift)

    def act(self, physical, noise=None):
        mu, log_std = self(physical)
        return (mu if noise is None else mu + log_std.exp() * noise).tanh()

    def first_weights(self):
        return (self.net[0].weight,)
