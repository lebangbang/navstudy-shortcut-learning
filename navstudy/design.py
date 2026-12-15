"""Predeclared configuration grid and reuse of identical training prefixes."""

from dataclasses import dataclass, replace
from itertools import product


SEEDS = (17, 31, 47, 61, 89)
VALIDATION_SEEDS = (101, 109)
ANCHOR = .015
CANDIDATES = (.003, .05)
SCALES = (1., .5, .15)
NOISES = (.025, .05, .10)
CHECKPOINTS = (0, 100, 300, 650, 1300, 2600)
BATCH = 192
LR = .003


@dataclass(frozen=True)
class Spec:
    c: float = .15
    lam: float = 0.
    noise: float = .025
    transform: str = "raw"
    compensated: bool = False
    matched: bool = False
    channel_lr: bool = False
    augmentation: str = "none"
    architecture: str = "shared"

    @property
    def inputs(self):
        return 384 if self.augmentation in ("copy", "extra", "independent", "invariance") else 192


def process(lam=0.):
    raw = Spec(lam=lam)
    return {"normal": replace(raw, c=1.), "low": raw, "matched": replace(raw, matched=True),
            "channel": replace(raw, channel_lr=True), "matched_channel": replace(raw, matched=True, channel_lr=True)}


def pilot_plan():
    return {"pilot": {(f"{c:g}_{lam:g}_{int(comp)}"): (Spec(c=c, lam=lam, compensated=comp), 650)
                     for c,lam,comp in product((.5,.15), CANDIDATES, (False,True))}}


def formal_plan(extra):
    low = Spec()
    anchor = replace(low, lam=ANCHOR)
    diagnostic = {"BC": anchor, "Augment": replace(anchor, augmentation="copy"),
                  "Invariance": replace(anchor, augmentation="invariance"),
                  "Gradient": replace(anchor, augmentation="gradient"),
                  "Oracle": replace(anchor, architecture="oracle")}
    stage_two = {f"c{c:g}_l{lam:g}_n{noise:g}": Spec(c=c, lam=lam, noise=noise)
                 for c,lam,noise in product(SCALES, (0.,ANCHOR), NOISES)}
    stage_two.update({f"c0.15_l0.015_n{noise:g}_comp": Spec(lam=ANCHOR, noise=noise, compensated=True)
                      for noise in NOISES})
    traj = process()
    init = dict(A=low, B=replace(low, augmentation="copy"), C=traj["matched"],
                D=replace(traj["matched"], augmentation="copy"))
    budget = {k: init[k] for k in ("A", "B")}
    budget.update(F=replace(low, augmentation="inplace"), E=replace(low, augmentation="extra"),
                  G=replace(low, augmentation="independent"))
    grid = {}
    for c,lam in product(SCALES, (0.,ANCHOR,extra)):
        grid[f"c{c:g}_l{lam:g}_raw"] = Spec(c=c, lam=lam)
        grid[f"c{c:g}_l{lam:g}_std"] = Spec(c=c, lam=lam, transform="standardize")
        if lam and c != 1.:
            grid[f"c{c:g}_l{lam:g}_comp"] = Spec(c=c, lam=lam, compensated=True)
    for lam in (0.,ANCHOR):
        grid[f"c0.15_l{lam:g}_restore"] = Spec(lam=lam, transform="restore")
    plans = {}
    for name, groups, cutoff in (("stage1",diagnostic,650), ("stage2",stage_two,650),
                                   ("stage3",{k:traj[k] for k in ("normal","low","matched")},2600),
                                   ("stage4",init,2600), ("stage5",budget,2600),
                                   ("stage6_grid",grid,650), ("stage6_process",traj,2600)):
        plans[name] = {key:(spec,cutoff) for key,spec in groups.items()}
    for name,lam in (("stage7_no_l2",0.),("stage7_l2",ANCHOR)):
        base = Spec(lam=lam)
        methods = dict(process(lam))
        methods.pop("normal")
        methods.update(standardize=replace(base,transform="standardize"),
                       augment=replace(base,augmentation="inplace"),
                       matched_augment=replace(base,matched=True,augmentation="inplace"),
                       standardize_augment=replace(base,transform="standardize",augmentation="inplace"),
                       oracle=replace(base,architecture="oracle"))
        if lam:
            methods.update(compensate=replace(base,compensated=True),
                           compensate_augment=replace(base,compensated=True,augmentation="inplace"))
        plans[name] = {key:(spec,2600) for key,spec in methods.items()}
    return plans


def unique_fits(plan):
    by_spec = {}
    for groups in plan.values():
        for spec, cutoff in groups.values():
            by_spec[spec] = max(cutoff, by_spec.get(spec, 0))
    return {f"fit_{i:03}": (spec,cutoff) for i,(spec,cutoff) in enumerate(by_spec.items(),1)}


def probes(steps):
    return sorted({steps, *range(0,min(steps,300)+1,25), *range(350,steps+1,50)})
