"""Run the seven stages, with separate validation and seed-level result files."""

import argparse
import csv
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .data import expert_log
from .design import ANCHOR, CANDIDATES, CHECKPOINTS, SEEDS, VALIDATION_SEEDS, formal_plan, pilot_plan, unique_fits
from .evaluate import Evaluation, STRESS, diagnostics
from .scale_methods import linear_sgd, ridge_solution
from .train import fit
from .world import DEFAULT, scenarios


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def dump(path, contents):
    path.write_text(json.dumps(contents, indent=2, ensure_ascii=False), encoding="utf-8")


def seed_run(out, seed, plan, quick, pilot):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = out / "seeds" / str(seed)
    root.mkdir(parents=True, exist_ok=False)
    fits = unique_fits(plan)
    baseline = {spec for phase in ("stage1","stage2") for spec,_ in plan.get(phase,{}).values()}
    frozen = {spec for spec,_ in plan.get("stage1",{}).values()}
    process = {spec for spec,_ in plan.get("stage6_process",{}).values()}
    specimens = {}
    train_n = 48 if quick else 320
    test_n = 48 if quick else (96 if pilot else 320)
    test_namespace = 861000 if pilot else 871000
    scene = scenarios(test_n,test_namespace+seed)
    stress = None if pilot else scenarios(test_n,874000+seed)
    np.savez_compressed(root / "scene.npz", **vars(scene))
    if stress is not None:
        np.savez_compressed(root / "scene_stress.npz", **vars(stress))
    book = {name:[] for name in ("rollouts","diagnostics","loss","rho_grid","stress","stress_diagnostics")}
    outputs = {}
    for i,(name,(spec,horizon)) in enumerate(fits.items(),1):
        key = spec.noise
        if key not in specimens:
            specimens[key] = expert_log(train_n,851000+seed,replace(DEFAULT,marker_noise=key))
            specimens[key].save(root / f"log_noise{key:g}.npz")
        steps = 50 if quick else horizon
        checkpoint = None if pilot else root / name
        if checkpoint:
            checkpoint.mkdir()
        print(f"seed={seed} {name} {i}/{len(fits)} updates={steps}",flush=True)
        model,traces,stats,losses,detail,dist = fit(spec,steps,specimens[key],scene,seed,
            checkpoint,full_grid=spec in baseline,validation=pilot)
        if spec in process:
            outputs[spec] = dist
        for keyname,rows in zip(("rollouts","diagnostics","loss","rho_grid"),(traces,stats,losses,detail)):
            book[keyname].extend(dict(fit=name,seed=seed,**row) for row in rows)
        if spec in frozen:
            frozen_step = min(650,steps)
            saved = torch.load(checkpoint/f"{frozen_step}.pt",map_location="cpu",weights_only=True)
            model.load_state_dict(saved["state"])
            evaluator = Evaluation(stress,STRESS)
            for mode,draw in (("center",None),("sample",886000+seed)):
                book["stress"].extend(dict(fit=name,seed=seed,step=frozen_step,mode=mode,**row)
                                      for row in evaluator.rollout(model,draw))
            tstd = torch.from_numpy(specimens[key].obs).std(0,unbiased=False)
            book["stress_diagnostics"].extend(dict(fit=name,seed=seed,step=frozen_step,**row)
                for row in diagnostics(model,stress,STRESS,spec.c,tstd))
    for name,rows in book.items():
        if rows:
            write_rows(root / f"{name}.csv",rows)
    if outputs:
        groups = plan["stage6_process"]
        reference = outputs[groups["normal"][0]]
        rows = []
        for label,(spec,_) in groups.items():
            for (step,shift,m,s),(a,b,mu,log_std) in zip(outputs[spec],reference,strict=True):
                assert (a,b)==(step,shift)
                rows.append(dict(seed=seed,method=label,step=step,shift=shift,
                    mu_max_abs=float(np.abs(m-mu).max()), log_std_max_abs=float(np.abs(s-log_std).max()),
                    center_rmse=float(np.mean((np.tanh(m)-np.tanh(mu))**2)**.5)))
        write_rows(root/"output_agreement.csv",rows)
    dump(root/"complete.json",dict(seed=seed,fit_count=len(fits),test_starts=test_n,training_episodes=train_n))


def run_seeds(out, seeds, plan, quick, pilot, workers):
    # Thread settings also apply while workers are importing NumPy/PyTorch.
    for env in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[env] = "1"
    if workers == 1:
        for seed in seeds:
            seed_run(out,seed,plan,quick,pilot)
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(seeds))) as pool:
            jobs = [pool.submit(seed_run,out,seed,plan,quick,pilot) for seed in seeds]
            for job in jobs:
                job.result()


def choose(out, seeds, quick):
    fits = unique_fits(pilot_plan())
    settings = {name:spec for name,(spec,_) in fits.items()}
    index = {}
    for seed in seeds:
        rows = read_rows(out/"seeds"/str(seed)/"rollouts.csv")
        shifts = {(r["fit"],int(r["step"]),r["shift"]):float(r["success"]) for r in rows}
        for (name,step,tag), value in shifts.items():
            if tag != "rotate" or step < (25 if quick else 300):
                continue
            spec = settings[name]
            index[seed,spec.c,spec.lam,spec.compensated,step] = min(value,shifts[name,step,"reverse"])
    scores = {str(lam):float(np.mean([index[seed,c,lam,True,step]-value
              for (seed,c,value_lam,comp,step),value in index.items()
              if lam==value_lam and not comp])) for lam in CANDIDATES}
    chosen = max(CANDIDATES,key=lambda lam:(scores[str(lam)],-lam))
    return dict(extra=chosen,anchor=ANCHOR,scores=scores,validation_only=True,seeds=list(seeds),
                quick=quick,rule="mean paired improvement in joint success from step 300 until 650")


def theory(out, seeds):
    import itertools
    rng = np.random.default_rng(876001)
    train = rng.normal(size=(3,8000))
    test = rng.normal(size=(3,24000))
    records = []
    for c,lam,sigma,comp in itertools.product((1.,.5,.15),(0.,.003,.015,.05),(.025,.05,.10),(False,True)):
        v = ridge_solution(c,lam,sigma,comp)
        x = np.column_stack((train[0],train[0]+sigma*train[1]))
        y = train[0]+.07*train[2]
        penalty = np.diag([1. if comp else 1/(c*c),1.])
        estim = np.linalg.solve(x.T @ x / len(x)+lam*penalty,x.T @ y/len(x))
        zz = np.column_stack((test[0], -test[0]+.025*test[1]))
        target = test[0]+.07*test[2]
        covariance = np.array([[1.,-1.],[-1.,1.+.025**2]])
        cross = np.array([1.,-1.])
        exact_risk = 1.+.07**2 - 2.*(v@cross) + v@covariance@v
        records.append(dict(c=c,lambda_=lam,sigma=sigma,compensated=int(comp),v_x=v[0],v_z=v[1],
                            fitted_x=estim[0],fitted_z=estim[1],
                            population_shift_risk=float(exact_risk),
                            population_on_test_mse=float(np.mean((zz@v-target)**2)),
                            empirical_shift_risk=float(np.mean((zz@estim-target)**2))))
    write_rows(out/"ridge.csv",records)
    write_rows(out/"linear_sgd.csv",[r for seed in seeds for r in linear_sgd(seed)])
    rows = []
    for seed in seeds:
        d = expert_log(320,851000+seed)
        rr = np.random.default_rng(877000+seed)
        id_ = rr.choice(len(d.obs),len(d.obs)//2,replace=False)
        aug = d.obs.copy()
        aug[id_,2:4] = rr.uniform(-1,1,(len(id_),2))+.025*rr.normal(size=(len(id_),2))
        for method,features in (("raw",d.obs),("half",aug)):
            cov = np.cov(np.column_stack((features,d.action)),rowvar=False,ddof=0)
            rows.append(dict(seed=seed,method=method, cov_xz=np.linalg.norm(cov[:2,2:4]),
                cov_az=np.linalg.norm(cov[4:,2:4]), cov_ax=np.linalg.norm(cov[4:,:2])))
    write_rows(out/"covariance.csv",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=("pilot","formal"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--quick",action="store_true")
    args = parser.parse_args()
    pilot = args.phase=="pilot"
    seeds = VALIDATION_SEEDS if pilot else SEEDS
    if args.quick:
        seeds = seeds[:1]
    if pilot:
        plan = pilot_plan()
    else:
        if args.selection is None and not args.quick:
            parser.error("Run the validation pilot and pass its --selection JSON.")
        selection = json.loads(args.selection.read_text(encoding="utf-8")) if args.selection else None
        if selection and (not selection["validation_only"] or set(seeds)&set(selection["seeds"])
                          or (selection["quick"] and not args.quick) or selection["extra"] not in CANDIDATES):
            parser.error("Selection must be valid and use disjoint validation seeds.")
        plan = formal_plan(selection["extra"] if selection else CANDIDATES[0])
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    start = perf_counter()
    fits = unique_fits(plan)
    aliases = {spec:name for name,(spec,_) in fits.items()}
    config = dict(phase=args.phase,seeds=seeds,quick=args.quick,optimizer="Adam",learning_rate=.003,
        betas=(.9,.999),epsilon=1e-8,optimizer_weight_decay=0.,clip_gradient=None,
        explicit_l2="lambda/2 * penalty",batch=192,checkpoint_steps=CHECKPOINTS,
        train_seed="851000 + seed",test_seed="871000 + seed",
        validation_seed="861000 + seed",stress_seed="874000 + seed",
        selection=None if pilot else selection,python=platform.python_version(),torch=str(torch.__version__),
        numpy=np.__version__,workers=args.workers,threads_per_worker=1,
        environment=dict(horizon=15,step_size=.2,success_radius=.075,
                         distance_range=(.26,1.12),test_marker_noise=.025,position_clip=False),
        fits={name:dict(**asdict(spec),updates=steps,inputs_per_step=spec.inputs)
              for name,(spec,steps) in fits.items()},
        stages={stage:{key:dict(fit=aliases[spec],cutoff=steps) for key,(spec,steps) in groups.items()}
                for stage,groups in plan.items()})
    dump(out/"configuration.json",config)
    run_seeds(out,seeds,plan,args.quick,pilot,args.workers)
    if pilot:
        dump(out/"selection.json",choose(out,seeds,args.quick))
    else:
        theory(out,seeds)
    dump(out/"complete.json",dict(fits=len(fits)*len(seeds),seconds=perf_counter()-start))


if __name__=="__main__":
    main()
