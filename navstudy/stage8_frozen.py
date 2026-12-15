"""Extend the testing budget of archived four-channel models without training."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from .evaluate import Evaluation, FOUR_SHIFTS, diagnostics
from .experiments import dump, read_rows, write_rows
from .policy import Policy
from .statistics import export, paired
from .world import DEFAULT, Scenarios, extend

TEST_HORIZONS = (10,15,20,30,60,100)
MODELS = {"BC":("stage1","BC"),"Augment":("stage1","Augment"),"Oracle":("stage1","Oracle"),
          "Compensate":("stage7_l2","compensate"),"Standardize":("stage7_l2","standardize")}
CHECKPOINT = 650


def load_policy(path):
    weight = torch.load(path,map_location="cpu",weights_only=True)
    model = Policy(4,weight["spec"]["architecture"]).eval()
    model.load_state_dict(weight["state"])
    return model, weight["spec"]


def failure_type(distance, radius):
    """Operational descriptors of unsuccessful paths, not inferred internal states."""
    tail = distance[-21:]
    if np.median(tail)<=3*radius and np.ptp(tail)>.015 and (np.diff(tail)>0).sum()>=5:
        return "near_oscillation"
    if distance[-1]-distance[0]>.2 and (np.diff(distance)>0).mean()>=.7:
        return "moves_away"
    if np.median(tail)>3*radius and np.ptp(tail)<.1:
        return "far_stall"
    if distance[-1]-distance[0]<-.1 and tail[-1]<tail[0]-.01:
        return "still_approaching"
    return "mixed"


def run(history, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=json.loads((history/"configuration.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True,exist_ok=False)
    raw=out/"trajectories"
    raw.mkdir()
    env=replace(DEFAULT,test_horizon=100)
    path_rows, endpoints, failures, effects, checks=[],[],[],[],[]
    known={(r["seed"],r["method"],r["mode"],r["shift"]):r
           for r in read_rows(history/"stages"/"stage1"/"rho_grid.csv")}
    for seed in cfg["seeds"]:
        folder=history/"seeds"/str(seed)
        with np.load(folder/"scene_mask0.npz") as saved:
            original=Scenarios(**dict(saved))
        scene=extend(original,100,seed)
        with np.load(folder/"log_mask0_noise0.025.npz") as log:
            standard=torch.from_numpy(log["obs"]).std(0,unbiased=False)
        eval_=Evaluation(scene,FOUR_SHIFTS,env)
        for method,(stage,label) in MODELS.items():
            alias=cfg["stages"][stage][label]["fit"]
            model,spec=load_policy(folder/alias/f"{CHECKPOINT}.pt")
            for item in diagnostics(model,scene,FOUR_SHIFTS,spec["c"],standard,env):
                effects.append(dict(seed=seed,method=method,**item))
            for mode,sample_seed in (("center",None),("sample",885000+seed)):
                result=eval_.rollout(model,sample_seed,trace=True,horizons=TEST_HORIZONS)
                positions=result["positions"]
                distance=np.linalg.norm(scene.goal[None,None]-positions,axis=-1)
                arrival=result["arrival"]
                cosine=result["cosines"]
                np.savez_compressed(raw/f"{seed}_{method}_{mode}.npz",positions=positions,
                                    goal=scene.goal,arrival=np.where(arrival<=100,arrival,0),
                                    distance=distance,cosine=cosine,start=scene.start)
                for i,shift in enumerate(FOUR_SHIFTS):
                    info=dict(seed=seed,method=method,mode=mode,shift=shift.name)
                    for t in range(101):
                        direction=cosine[t-1,i] if t else np.array([])
                        valid=direction[np.isfinite(direction)]
                        path_rows.append(dict(**info,step=t,success=float(np.mean(arrival[i]<=t)),
                            distance=float(distance[t,i].mean()),
                            active_cosine=float(valid.mean()) if len(valid) else "",
                            cosine_count=len(valid)))
                    for t in TEST_HORIZONS:
                        metrics=result["snapshots"][t][i]
                        failed=arrival[i]>t
                        tail=distance[t,i][failed]
                        endpoints.append(dict(**info,horizon=t,
                            **{k:v for k,v in metrics.items() if k not in ("shift","arrival")},
                            early_cosine=float(np.nanmean(cosine[0,i])),
                            n_failed=int(failed.sum()),failed_median=float(np.median(tail)) if len(tail) else "",
                            failed_q10=float(np.quantile(tail,.1)) if len(tail) else "",
                            failed_q90=float(np.quantile(tail,.9)) if len(tail) else ""))
                    bins=Counter(failure_type(distance[:,i,j],env.success_radius)
                                 for j in np.flatnonzero(arrival[i]>100))
                    for category in ("near_oscillation","moves_away","far_stall","still_approaching","mixed"):
                        failures.append(dict(**info,category=category,n=bins[category],all_starts=len(arrival[i]),
                            rate_all=bins[category]/len(arrival[i])))
                    archived=known.get((str(float(seed)),method,mode,shift.name))
                    if archived:
                        current=result["snapshots"][15][i]
                        assert current["success"]==float(archived["success"]), (info,current,archived)
                        assert abs(current["distance"]-float(archived["distance"])) < 2e-5
                        checks.append(dict(**info,success_15=current["success"],
                                          distance_delta=current["distance"]-float(archived["distance"])))
        print("frozen seed",seed,flush=True)
    key=("method","mode","shift")
    export(out,"curves",path_rows,(*key,"step"),("success","distance","active_cosine"))
    measures=("success","distance","first_progress","early_cosine","n_failed","failed_median","failed_q10","failed_q90")
    export(out,"endpoints",endpoints,(*key,"horizon"),measures)
    export(out,"paired_horizon",list(paired(endpoints,("seed",*key),"horizon",
                  [(15,t) for t in (20,30,60,100)],("success","distance"))),
           (*key,"contrast"),("success","distance"))
    export(out,"failure_patterns",failures,(*key,"category"),("rate_all",))
    export(out,"fixed_state",effects,("method","shift"),("action_l2","sym_kl","action_physical_marker",
                                                       "action_physical_true"))
    assert len(checks)==120, len(checks)
    write_rows(out/"archived_15_check.csv",checks)
    dump(out/"configuration.json",dict(checkpoint=CHECKPOINT,horizons=TEST_HORIZONS,seeds=cfg["seeds"],
        models=MODELS,source=str(history.name),env=asdict(env),archived_prefix_cases=len(checks),
        tail_seed="SeedSequence([seed,41321])",policy_noise_seed="885000+seed, one shared draw per step",
        raw_arrival_unobserved=0,scope="frozen weights",n_starts=320))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",type=Path,default=Path("results/history/formal"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.history,args.out)


if __name__=="__main__":
    main()
