"""Run two small, paired Flow Matching fits on generated navigation logs."""

import argparse
import json
import math
from pathlib import Path

import torch

from navstudy.augment import replace_marker
from navstudy.data import expert_log
from navstudy.design import BATCH, LR
from navstudy.stage10_replay import setup
from navstudy.stage12_eval import measure, rollout, sources
from navstudy.stage12_train import balanced_times, model_for, rng
from navstudy.train import batches
from navstudy.world import DEFAULT, HORIZON, scenarios


def fit(arm, seed, obs, targets, order):
    model = model_for(arm, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, foreach=True)
    noise = rng(1212000 + seed)
    times = rng(1213000 + seed)
    replacement = rng(976000 + seed)
    last_loss = 0.0
    for step in order:
        features, action = obs[step], targets[step]
        tau, _ = balanced_times(times)
        source = torch.randn(BATCH, 2, generator=noise)
        if arm == "F_uniform":
            features = replace_marker(features, torch.arange(BATCH // 2), replacement)
        target = action.atanh()
        point = (1 - tau) * source + tau * target
        loss = (model(features, point, tau) - (target - source)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        last_loss = loss.item()
        if not math.isfinite(last_loss):
            raise ValueError(f"{arm}: non-finite loss")
    return model, last_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")

    setup()
    log = expert_log(320, 1210000 + args.seed, DEFAULT)
    obs, targets = torch.from_numpy(log.obs), torch.from_numpy(log.action)
    order = batches(obs, args.steps, 1211000 + args.seed)
    probes = sources(args.seed, 128, 8, False)
    scene = scenarios(128, 1220000 + args.seed)
    eps = torch.randn(HORIZON, 128, 2, generator=rng(1221000 + args.seed))
    report = dict(
        purpose="CPU demo on a freshly generated expert log",
        seed=args.seed, updates=args.steps, batch=BATCH,
        input_scale=0.15, train_starts=320, test_starts=128, expert_log_rows=len(obs),
    )
    for arm in ("F_low", "F_uniform"):
        model, last_loss = fit(arm, args.seed, obs, targets, order)
        report[arm] = dict(last_loss=last_loss, **measure(model, *probes), **rollout(model, scene, eps))
        if not all(math.isfinite(v) for v in report[arm].values()):
            raise ValueError(f"{arm}: non-finite metric")
    output = json.dumps(report, indent=2, allow_nan=False)
    print(output)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            handle.write(output + "\n")


if __name__ == "__main__":
    main()
