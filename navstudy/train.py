"""Fixed-log training and one continuous checkpoint trajectory per fit."""

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from .augment import replace_marker
from .design import BATCH, CHECKPOINTS, LR, probes
from .evaluate import Evaluation, ID, RHO, REV, ROT, diagnostics, initial_obs
from .losses import jacobian, kl, l2, nll
from .scale_methods import adam_update, initial_model
from .world import DEFAULT


def batches(x, steps, seed):
    rng = torch.Generator().manual_seed(seed)
    return torch.randint(len(x), (steps, BATCH), generator=rng)


def fit(spec, steps, data, scene, seed, checkpoint=None, *, full_grid=False, validation=False,
        config=DEFAULT):
    x = torch.from_numpy(data.obs)
    y = torch.from_numpy(data.action)
    init_seed = 881000 + seed
    model = initial_model(spec, x, init_seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0., foreach=True)
    base = batches(x, steps, 882000 + seed)
    extra = None
    style = spec.augmentation
    if style in ("extra", "independent"):
        extra = batches(x, steps, 883000 + seed)
    rng = torch.Generator().manual_seed(884000+seed)
    positions = (torch.arange(96) if style == "inplace" else torch.arange(BATCH))
    repeated = style in ("copy", "extra", "independent")
    shifts = (ID, ROT, REV)
    evaluation = Evaluation(scene, shifts, config)
    train_std = x.std(0, unbiased=False)
    major_steps = set(CHECKPOINTS) | {steps}
    stats, traces, losses, details, distributions = [], [], [], [], []
    elapsed = 0.
    previous = 0
    for step in probes(steps):
        start = perf_counter()
        for index in range(previous, step):
            obs, action = x[base[index]], y[base[index]]
            if style == "inplace":
                obs = replace_marker(obs, positions, rng)
            if repeated:
                second = obs if extra is None else x[extra[index]]
                labels = action if extra is None else y[extra[index]]
                if style != "extra":
                    second = replace_marker(second, positions, rng)
                obs, action = torch.cat((obs, second)), torch.cat((action, labels))
            obs.requires_grad_(style == "gradient")
            params = model(obs)
            likelihood = nll(params, action).mean()
            objective = likelihood
            if style == "invariance":
                other = model(replace_marker(obs, positions, rng))
                objective = objective + .25 * (kl(params, other)+kl(other, params)).mean()
            if style == "gradient":
                slopes = jacobian(torch.cat(params, 1), obs, training=True)
                objective = objective + 2. * slopes[:,:,2:4].square().mean()
            if spec.lam:
                objective = objective + .5 * spec.lam * l2(model, spec.c, spec.compensated)
            opt.zero_grad(set_to_none=True)
            objective.backward()
            adam_update(opt, model, spec)
            losses.append(dict(step=index+1, train_nll=likelihood.item(), objective=objective.item()))
        if step > previous:
            elapsed += perf_counter()-start
            if not np.isfinite(losses[-1]["objective"]):
                raise FloatingPointError(f"Nonfinite objective at step {step}: {spec!r}")
        previous = step
        timings = dict(step=step, processed=step*spec.inputs, train_seconds=elapsed)
        outcome = evaluation.rollout(model)
        traces.extend(dict(**timings, **r) for r in outcome)
        if step in major_steps and not validation:
            cf_shifts = shifts
            if full_grid and step == min(650,steps):
                cf_shifts = tuple(dict.fromkeys((*cf_shifts,*RHO)))
                detailed = Evaluation(scene, cf_shifts, config)
                details.extend(dict(step=step,mode=mode,**row)
                               for mode, draw in (("center",None),("sample",885000+seed))
                               for row in detailed.rollout(model,draw))
            with torch.no_grad():
                clean = nll(model(x),y).mean().item()
                for shift in shifts:
                    values = model(initial_obs(scene,shift,config))
                    distributions.append((step,shift.name,*[z.numpy().copy() for z in values]))
            for row in diagnostics(model,scene,cf_shifts,spec.c,train_std,config):
                stats.append(dict(**timings, clean_nll=clean, **weight_metrics(model), **row))
            if checkpoint:
                torch.save(dict(state=model.state_dict(), spec=asdict(spec), step=step),
                           checkpoint / f"{step}.pt")
    return model, traces, stats, losses, details, distributions


def weight_metrics(model):
    output = {}
    for name, cols in (("true",slice(0,2)), ("marker",slice(2,4))):
        weights = model.first_weights()
        values = torch.cat([w.detach()[:, cols] for w in weights])
        grads = torch.cat([w.grad[:, cols] if w.grad is not None else torch.zeros_like(w[:, cols])
                          for w in weights])
        gain = model.gain[cols]
        output.update({f"w_{name}": values.norm().item(), f"effective_w_{name}": (values*gain).norm().item(),
                       f"g_{name}": grads.norm().item(), f"effective_g_{name}": (grads/gain).norm().item()})
    return output
