"""Controlled retraining across expert logs and initial-state distributions."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import torch

from .data import expert_log
from .design import ANCHOR, SEEDS, Spec
from .evaluate import Evaluation, FOUR_SHIFTS, diagnostics
from .experiments import dump, read_rows, write_rows
from .stage0 import RADIAL
from .stage8_frozen import load_policy
from .statistics import export, paired
from .train import fit
from .world import DEFAULT, scenarios


def design():
    regimes = dict(
        base=DEFAULT,t10=replace(DEFAULT,train_horizon=10),t30=replace(DEFAULT,train_horizon=30),
        t60=replace(DEFAULT,train_horizon=60),k1_5=replace(DEFAULT,expert_gain=1.5),
        k3=replace(DEFAULT,expert_gain=3.),s0_05=replace(DEFAULT,expert_noise=.05),
        s0_2=replace(DEFAULT,expert_noise=.2),
        gaussian=replace(DEFAULT,initial_distance_distribution="gaussian"),
        area=replace(DEFAULT,initial_distance_distribution="area"),
    )
    methods={"BC":Spec(lam=ANCHOR),"Augment":Spec(lam=ANCHOR,augmentation="inplace"),
             "Oracle":Spec(lam=ANCHOR,architecture="oracle"),
             "Compensate":Spec(lam=ANCHOR,compensated=True),
             "Standardize":Spec(lam=ANCHOR,transform="standardize")}
    plan = []
    for family, names in (("train_horizon",("t10","base","t30","t60")),
                           ("expert",("base","k1_5","k3","s0_05","s0_2")),
                           ("shape",("base","gaussian","area")),
                           ("matched_rows",("rows_base","rows_k1_5"))):
        for name in names:
            options=("BC","Augment","Oracle")
            if family=="expert" and name in ("base","k1_5","s0_2"):
                options+=("Compensate","Standardize")
            if family=="shape" and name=="area":
                options+=("Compensate","Standardize")
            if family=="matched_rows":
                options=("BC","Augment")
            plan.extend((family,name,label,methods[label],650) for label in options)
    for env in ("base","k3"):
        for c in (1.,.5,.15):
            for lam in (0.,ANCHOR):
                spec=Spec(c=c,lam=lam)
                plan.append(("mechanism_grid",env,f"c{c:g}_l{lam:g}_ordinary",spec,650))
                if lam and c!=1.:
                    plan.append(("mechanism_grid",env,f"c{c:g}_l{lam:g}_compensated",
                                 replace(spec,compensated=True),650))
        for label,spec in (("normal",Spec(c=1.)),("low",Spec()),("matched",Spec(matched=True))):
            plan.append(("process",env,label,spec,2600))
    return regimes,plan


def fingerprint(dataset):
    hashed=sha256()
    for name,array in vars(dataset).items():
        hashed.update(name.encode("ascii"))
        hashed.update(str((array.shape,array.dtype)).encode("ascii"))
        hashed.update(np.ascontiguousarray(array).view(np.uint8))
    return hashed.hexdigest()


def seed_run(out, seed, calibrated, quick):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root=out/"seeds"/str(seed)
    (root/"logs").mkdir(parents=True)
    (root/"fits").mkdir()
    regimes,plan=design()
    n=48 if quick else 320
    training_seed=911000+seed
    testing_seed=912000+seed
    rows=[]
    datasets={name:expert_log(n,training_seed,env) for name,env in regimes.items()}
    limit=min(len(datasets[key].obs) for key in ("base","k1_5"))
    for key in ("base","k1_5"):
        raw=datasets[key]
        generator=np.random.default_rng(913000+seed)
        ids=(np.sort(generator.choice(len(raw.obs),limit,replace=False))
             if len(raw.obs)>limit else np.arange(limit))
        datasets["rows_"+key]=raw.subset(ids)
        regimes["rows_"+key]=regimes[key]
        np.save(root/"logs"/f"rows_{key}_indices.npy",ids)
    identities={}
    for name,log in datasets.items():
        fingerprint_=fingerprint(log)
        path=identities.setdefault(fingerprint_,name)
        if path==name:
            log.save(root/"logs"/f"{path}.npz")
        counts=np.bincount(log.episode,minlength=n)
        norms=np.linalg.norm(log.obs[:,:2],axis=1)
        rows.append(dict(seed=seed,regime=name,n_episodes_generated=n,n_episodes_retained=int((counts>0).sum()),
                         n_rows=len(log.obs),rows_per_generated_episode=float(counts.mean()),
                         true_distance_mean=float(norms.mean()),near_fraction=float(np.mean(norms<.2)),
                         sha256=fingerprint_,canonical_log=path))
    write_rows(root/"log_stats.csv",rows)
    identities = {r["regime"]:r["sha256"] for r in rows}
    grouped=defaultdict(list)
    for family,regime,label,spec,limit in plan:
        env=regimes[regime]
        # Evaluation geometry is part of identity. A prefix is only reused at its declared step.
        k=(identities[regime],spec,env.initial_distance_distribution,env.initial_distance_range,
           env.step_size,env.success_radius,env.marker_noise)
        grouped[k].append((family,regime,label,50 if quick else limit))
    all_results, all_diagnostics, all_paths, all_losses, index = [],[],[],[],[]
    milestones=tuple(sorted({15,calibrated}))
    test_config=replace(DEFAULT,test_horizon=calibrated)
    scenes = {shape:scenarios(n,testing_seed,replace(test_config,initial_distance_distribution=shape))
              for shape in RADIAL}
    for i,(key,entries) in enumerate(grouped.items(),1):
        name=f"fit_{i:03}"
        folder=root/"fits"/name
        folder.mkdir()
        identity,spec,shape,*_=key
        steps=max(r[-1] for r in entries)
        print(f"seed={seed} {name} {i}/{len(grouped)} updates={steps} "+",".join(x[1]+"/"+x[2] for x in entries),
              flush=True)
        train_set=datasets[entries[0][1]]
        # All primary fits use unchanged h, radius and marker noise. The scoped input distribution can vary.
        env=replace(DEFAULT,initial_distance_distribution=shape)
        _,trace,_,loss,_,_=fit(spec,steps,train_set,scenes[shape],seed,folder,config=env)
        all_losses.extend(dict(fit=name,seed=seed,**r) for r in loss)
        index.append(dict(fit=name,sha256=identity,steps=steps,spec=asdict(spec),aliases=entries,
                          test_distribution=shape))
        std=torch.from_numpy(train_set.obs).std(0,unbiased=False)
        for step in sorted({r[-1] for r in entries}):
            model,_=load_policy(folder/f"{step}.pt")
            rel=[x for x in entries if x[-1]==step]
            use_cross=any(family=="shape" for family,*_ in rel)
            tests=RADIAL if use_cross else (shape,)
            for tested in tests:
                test_scene=scenes[tested]
                metrics=Evaluation(test_scene,FOUR_SHIFTS,test_config).rollout(model,horizons=milestones)
                data=diagnostics(model,test_scene,FOUR_SHIFTS,spec.c,std)
                applicable=[x for x in rel if tested==shape or x[0]=="shape"]
                for family,regime,label,budget in applicable:
                    info=dict(seed=seed,family=family,regime=regime,method=label,train_shape=shape,
                              test_shape=tested,updates=budget,fit=name)
                    for t,result in metrics.items():
                        all_results.extend(dict(**info,horizon=t,**r) for r in result)
                    all_diagnostics.extend(dict(**info,**r) for r in data)
            for family,regime,label,budget in rel:
                if family=="process":
                    all_paths.extend(dict(seed=seed,regime=regime,method=label,fit=name,**r)
                                     for r in trace if r["step"]<=budget)
    for filename,r in (("evaluations",all_results),("diagnostics",all_diagnostics),
                       ("process_paths",all_paths),("loss",all_losses)):
        write_rows(root/f"{filename}.csv",r)
    dump(root/"fits.json",index)
    return len(grouped)


def numeric(r, strings):
    return {k:(float(v) if k not in strings and v!="" else v) for k,v in r.items()}


def analyze(out, seeds):
    strings={"family","regime","method","train_shape","test_shape","fit","shift","sha256","canonical_log"}
    tables={name:[numeric(r,strings) for seed in seeds for r in read_rows(out/"seeds"/str(seed)/f"{name}.csv")]
            for name in ("evaluations","diagnostics","process_paths","log_stats")}
    keys=("family","regime","method","train_shape","test_shape","updates","shift")
    measures=("success","distance","first_progress")
    export(out,"evaluations",tables["evaluations"],(*keys,"horizon"),measures)
    diagnostics_measures=("action_l2","sym_kl","action_physical_marker","action_physical_true")
    export(out,"diagnostics",tables["diagnostics"],keys,diagnostics_measures)
    export(out,"process_paths",tables["process_paths"],("regime","method","step","shift"),measures)
    export(out,"log_stats",tables["log_stats"],("regime",),
           ("n_rows","rows_per_generated_episode","true_distance_mean","near_fraction","n_episodes_retained"))
    conditions=[("BC","Augment"),("BC","Compensate"),("BC","Standardize"),("BC","Oracle"),
                ("low","normal"),("low","matched")]
    strata=("seed","family","regime","train_shape","test_shape","updates","shift","horizon")
    export(out,"paired_methods",list(paired(tables["evaluations"],strata,"method",conditions,measures)),
           (*strata[1:],"contrast"),measures)
    dstrata=strata[:-1]
    export(out,"paired_diagnostics",list(paired(tables["diagnostics"],dstrata,"method",
                  conditions,diagnostics_measures)),(*dstrata[1:],"contrast"),diagnostics_measures)
    scenario_effects=[]
    groups=[r for r in tables["evaluations"] if r["train_shape"]==r["test_shape"] and r["family"]!="process"]
    repeats=("seed","family","method","updates","shift","horizon")
    scenario_effects=list(paired(groups,repeats,"regime",
        [("base",x) for x in ("t10","t30","t60","k1_5","k3","s0_05","s0_2","area","gaussian")]
        + [("rows_base","rows_k1_5")],measures))
    export(out,"paired_regimes",scenario_effects,(*repeats[1:],"contrast"),measures)
    grid=[r for r in tables["evaluations"] if r["family"]=="mechanism_grid"]
    contrasts=[(f"c{c:g}_l0.015_ordinary",f"c{c:g}_l0.015_compensated") for c in (.5,.15)] + [
        (f"c{c:g}_l0_ordinary",f"c{c:g}_l0.015_ordinary") for c in (1.,.5,.15)]
    export(out,"paired_grid",list(paired(grid,("seed","regime","horizon","shift"),"method",
            contrasts,measures)),("regime","horizon","shift","contrast"),measures)
    shape=[r for r in tables["evaluations"] if r["family"]=="shape"]
    shift_pairs=[(s,"id") for s in ()]  # filled below in the order matched, alternate
    shift_pairs=[("id",s.name) for s in FOUR_SHIFTS[1:]]
    export(out,"paired_marker",list(paired(shape,("seed","regime","method","train_shape","test_shape",
           "horizon"),"shift",shift_pairs,measures)),("regime","method","train_shape","test_shape","horizon","contrast"),measures)
    start_effects=[]
    for train_shape in RADIAL:
        group=[r for r in shape if r["train_shape"]==train_shape]
        start_effects.extend(paired(group,("seed","regime","method","train_shape","horizon","shift"),
            "test_shape",[(train_shape,t) for t in RADIAL if t!=train_shape],measures))
    export(out,"paired_start_distribution",start_effects,
           ("regime","method","train_shape","horizon","shift","contrast"),measures)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    calibration=json.loads(args.calibration.read_text(encoding="utf-8"))
    calibrated=calibration["selected_horizon"]
    if calibrated is None or (not args.quick and calibration["quick"]):
        p.error("Use a successful formal environmental calibration.")
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    seeds=SEEDS[:1] if args.quick else SEEDS
    regimes, plan=design()
    dump(out/"configuration.json",dict(seeds=seeds,quick=args.quick,calibrated_horizon=calibrated,
         train_seed="911000+seed",test_seed="912000+seed",n_trajectories=48 if args.quick else 320,
         n_starts=48 if args.quick else 320,regimes={k:asdict(v) for k,v in regimes.items()},
         plan=[(family,regime,label,asdict(spec),steps) for family,regime,label,spec,steps in plan],
         init_seed="881000+seed",Adam_lr=.003,batch=192,conditional_seed_ci="Student t; descriptive",
         scientific_scope="all observations four dimensional, dynamics fixed"))
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=min(args.workers,len(seeds))) as pool:
        count=sum(pool.map(seed_run,[out]*len(seeds),seeds,[calibrated]*len(seeds),[args.quick]*len(seeds)))
    analyze(out,seeds)
    dump(out/"complete.json",dict(fits=count,seconds=perf_counter()-start))


if __name__=="__main__":
    main()
