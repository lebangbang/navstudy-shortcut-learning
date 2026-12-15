"""Batched closed-loop tests and paired fixed-state diagnostics."""

from dataclasses import dataclass

import numpy as np
import torch

from .losses import jacobian, kl
from .world import DEFAULT, observe


@dataclass(frozen=True)
class Shift:
    name: str
    rho: float = 1.
    rotate: bool = False
    gain: float = 1.


ID, ROT, REV = Shift("id"), Shift("rotate", rotate=True), Shift("reverse", -1.)
RHO = (ID, Shift("rho+0.5", .5), Shift("random", 0.), Shift("rho-0.5", -.5), REV)
STRESS = (ID, ROT, REV, Shift("random", 0.), Shift("gain2", gain=2.),
          Shift("rotate_gain2", rotate=True, gain=2.), Shift("rotate_gain0.5", rotate=True, gain=.5))
FOUR_SHIFTS = (ID,ROT,REV,Shift("random",0.))


class Evaluation:
    def __init__(self, scene, shifts, config=DEFAULT):
        self.scene = scene
        self.shifts = tuple(shifts)
        self.count = len(scene.start)
        self.config = config
        self.start = torch.from_numpy(scene.start)
        self.goal = torch.from_numpy(scene.goal)
        self.rho = torch.tensor([s.rho for s in self.shifts])[:, None, None]
        self.gain = torch.tensor([s.gain for s in self.shifts])[:, None, None]
        self.turn = torch.tensor([s.rotate for s in self.shifts])[:, None, None]
        self.base_noise = config.marker_noise * torch.from_numpy(scene.jitter)[:, None]
        self.distractors = torch.from_numpy(scene.distractor)[:, None]

    @torch.no_grad()
    def rollout(self, model, sample_seed=None, *, trace=False, horizons=()):
        config = self.config
        steps = config.test_horizon
        if len(self.scene.jitter) < steps:
            raise ValueError("Scenario noise is shorter than the evaluation horizon.")
        pos = self.start.expand(len(self.shifts), -1, -1).clone()
        initial_delta = self.goal - pos
        active = torch.ones(pos.shape[:-1], dtype=torch.bool)
        arrival = torch.full(active.shape, steps + 1)
        rng = None if sample_seed is None else torch.Generator().manual_seed(sample_seed)
        positions = [pos.numpy().copy()] if trace else None
        cosines = []
        snapshots = {}
        milestones = set(horizons) | {steps}
        for t in range(steps):
            delta = self.goal - pos
            rotated = torch.stack((-delta[..., 1], delta[..., 0]), -1)
            heading = torch.where(self.turn, rotated, delta)
            marker = self.rho * self.gain * heading + (1-self.rho.abs()) * self.distractors[t] + self.base_noise[t]
            x = torch.cat((delta, marker), -1)
            # Repeat one draw per paired starting scene across sensor interventions.
            noise = None if rng is None else torch.randn(self.count, 2, generator=rng).repeat(len(self.shifts), 1)
            a = model.act(x.flatten(0, 1), noise).reshape_as(pos)
            if trace:
                denominator = torch.linalg.vector_norm(delta,dim=-1)*torch.linalg.vector_norm(a,dim=-1)
                direction = (delta*a).sum(-1)/denominator.clamp_min(1e-12)
                cosines.append(torch.where(active & (denominator>1e-12),direction,torch.nan).numpy())
            pos += config.step_size * a * active[..., None]
            distance = torch.linalg.vector_norm(self.goal-pos, dim=-1)
            if t == 0:
                progress = (torch.linalg.vector_norm(initial_delta, dim=-1)-distance).mean(1)
            hit = active & (distance <= config.success_radius)
            arrival[hit] = t+1
            active &= ~hit
            if trace:
                positions.append(pos.numpy().copy())
            if t+1 in milestones:
                snapshots[t+1] = [
                    dict(shift=shift.name, success=float((~active[i]).double().mean()),
                         distance=float(distance[i].mean()),
                         arrival=float(arrival[i].clamp_max(t+2).float().mean()),
                         first_progress=float(progress[i]))
                    for i,shift in enumerate(self.shifts)]
        if trace:
            return dict(positions=np.asarray(positions),cosines=np.asarray(cosines),
                        arrival=arrival.numpy(),snapshots=snapshots)
        return snapshots if horizons else snapshots[steps]


def initial_obs(scene, shift, config=DEFAULT):
    return torch.from_numpy(observe(scene.goal-scene.start, scene.jitter[0], scene.distractor[0],
                                   rho=shift.rho, rotate=shift.rotate, gain=shift.gain,
                                   noise=config.marker_noise))


def diagnostics(model, scene, shifts, c, train_std, config=DEFAULT):
    rows = []
    clean = initial_obs(scene, ID, config).requires_grad_()
    params = model(clean)
    act = params[0].tanh()
    distribution = jacobian(torch.cat(params, 1), clean, training=False)
    movement = jacobian(model.act(clean), clean)
    sensor_scale = clean.new_tensor([c, c, 1., 1.])
    with torch.no_grad():
        for target in shifts:
            cf = model(initial_obs(scene,target,config))
            values = dict(shift=target.name,
                          action_l2=torch.linalg.vector_norm(act-cf[0].tanh(),dim=1).mean().item(),
                          sym_kl=(.5*(kl(params,cf)+kl(cf,params))).mean().item())
            for name, physical in (("action",movement),("distribution",distribution)):
                coordinate = {"physical":physical,"sensor":physical/sensor_scale,
                              "standardized":physical*train_std,"network":physical/model.gain}
                for basis,matrix in coordinate.items():
                    for part,cols in (("true",slice(0,2)),("marker",slice(2,4))):
                        values[f"{name}_{basis}_{part}"] = torch.linalg.vector_norm(
                            matrix[:,:,cols],dim=(1,2)).mean().item()
            rows.append(values)
    return rows
