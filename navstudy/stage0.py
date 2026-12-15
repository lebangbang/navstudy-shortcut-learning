"""Expert-only environment calibration with common random numbers."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .data import expert_action
from .experiments import dump, write_rows
from .world import DEFAULT, scenarios, transition

HORIZONS = (5,10,15,20,30,60,100)
GAINS = (1.,1.5,2.,2.15,2.5,3.,4.)
NOISES = (0.,.025,.05,.1,.2,.3)
RADIAL = ("radius","gaussian","area")
RANGES = ((.15,.8),(.26,1.12),(.5,1.5))
SEED = 901200


def design():
    queue = dict(
        gain={f"{x:g}":replace(DEFAULT,expert_gain=x) for x in GAINS},
        noise={f"{x:g}":replace(DEFAULT,expert_noise=x) for x in NOISES},
        gain_noise={f"{k:g}/{s:g}":replace(DEFAULT,expert_gain=k,expert_noise=s)
                    for k in (1.5,2.15,3.) for s in (.05,.1,.2)},
        shape={x:replace(DEFAULT,initial_distance_distribution=x) for x in RADIAL},
        distance={f"{a:g}/{b:g}":replace(DEFAULT,initial_distance_range=(a,b)) for a,b in RANGES},
        movement={f"{x:g}":replace(DEFAULT,step_size=x) for x in (.1,.2,.3)},
        radius={f"{x:g}":replace(DEFAULT,success_radius=x) for x in (.05,.075,.1)},
    )
    return queue


def expert_run(scene, innovations, config, horizons):
    pos = scene.start.copy()
    n = len(pos)
    reached = np.zeros(n,dtype=np.int16)
    remaining = {}
    path = []
    for step, innovation in enumerate(innovations,1):
        delta = scene.goal-pos
        action = expert_action(delta,innovation,config)
        if step == 1:
            clean = expert_action(delta,np.zeros_like(innovation),config)
            diff = np.linalg.norm(action-clean,axis=1)
            saturation = (np.abs(action)>.95).mean(axis=1)
        active = reached==0
        pos[active] = transition(pos[active],action[active],config)
        distance = np.linalg.norm(scene.goal-pos,axis=1)
        reached[active & (distance<=config.success_radius)] = step
        if step in horizons:
            remaining[step] = distance.copy()
        path.append(dict(step=step,success=float(np.mean(reached>0)),distance=float(distance.mean())))
    return reached,remaining,path,diff,saturation


def summarize_horizon(reached, distances, horizon, chosen):
    observed = (reached[chosen]>0) & (reached[chosen]<=horizon)
    sample = reached[chosen][observed]
    return dict(n=int(chosen.sum()),success=float(observed.mean()),unreached=int((~observed).sum()),
                q10_arrival=float(np.quantile(sample,.1)) if len(sample) else "",
                median_arrival=float(np.quantile(sample,.5)) if len(sample) else "",
                q90_arrival=float(np.quantile(sample,.9)) if len(sample) else "",
                final_distance=float(np.mean(distances[chosen])),
                failed_distance=float(np.mean(distances[chosen][~observed])) if not observed.all() else "")


def run(out, n=10000, quick=False):
    if not quick and n<10000:
        raise ValueError("Formal calibration needs at least 10,000 starts per setting.")
    out.mkdir(parents=True,exist_ok=False)
    points=out/"scenarios"
    points.mkdir()
    raw=out/"raw"
    raw.mkdir()
    fits={config:f"expert_{i:02}" for i,config in enumerate(
          dict.fromkeys(c for group in design().values() for c in group.values()),1)}
    noise=np.random.default_rng(SEED+1).normal(size=(100,n,2))
    summaries,curves,actions,starts,passed=[],[],[],[],[]
    for config,key in fits.items():
        # Stage 0 only needs starts and goals, not policy marker sequences.
        scene=scenarios(n,SEED,config,horizon=1)
        arrives,distances,path,differences,saturation=expert_run(scene,noise,config,HORIZONS)
        r=np.linalg.norm(scene.goal-scene.start,axis=1)
        np.savez_compressed(raw/f"{key}.npz",arrival=arrives,initial_radius=r,
                            first_action_change=differences,first_saturation=saturation,
                            **{f"distance_{t}":d for t,d in distances.items()})
        full={"all":np.ones(n,dtype=bool),"near":r<.5,"middle":(r>=.5)&(r<.85),"far":r>=.85}
        for family,group in design().items():
            for level,value in group.items():
                if config!=value:
                    continue
                info=dict(family=family,level=level,fit=key)
                curves.extend(dict(**info,**r_) for r_ in path)
                actions.append(dict(**info,initial_action_noise_l2=float(differences.mean()),
                                    initial_saturation=float(saturation.mean())))
                starts.append(dict(**info,radius_mean=float(r.mean()),radius_sd=float(r.std(ddof=1)),
                                   radius_p10=float(np.quantile(r,.1)),radius_p90=float(np.quantile(r,.9))))
                if family in ("shape","distance"):
                    np.savez_compressed(points/f"{key}.npz",start=scene.start,goal=scene.goal,radius=r)
                for horizon,distance in distances.items():
                    for bin_name,chosen in full.items():
                        if chosen.any():
                            summaries.append(dict(**info,horizon=horizon,bin=bin_name,
                                                  **summarize_horizon(arrives,distance,horizon,chosen)))
        print("expert",key,asdict(config),flush=True)
    # Reserve an extended budget and require success even in the far stratum.
    calibration = {("gain",str(x)) for x in (1.5,2.15,3)} | {
        ("noise","0.05"),("noise","0.1"),("noise","0.2"),
        *(("shape",shape) for shape in RADIAL)}
    for horizon in (20,30,60,100):
        observed=[row["success"] for row in summaries if (row["family"],row["level"]) in calibration
                  and row["horizon"]==horizon and row["bin"] in ("all","far")]
        passed.append(dict(horizon=horizon,min_success=min(observed),comparisons=len(observed)))
    selected=next((r["horizon"] for r in passed if r["min_success"]>=.99),None)
    dump(out/"calibration.json",dict(n=n,seed=SEED,selected_horizon=selected,quick=quick,
        checks=passed,regimes=sorted(calibration),threshold=.99,
        rule="first extended T in 20/30/60/100 with success >= .99 overall and for r>=.85 in all selected one-factor settings",
        distance_bins={"near":"r<.5","middle":".5<=r<.85","far":"r>=.85"},
        fits={key:asdict(config) for config,key in fits.items()}))
    for name,rows in (("summary",summaries),("curves",curves),("action_stats",actions),("start_stats",starts)):
        write_rows(out/f"{name}.csv",rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--n",type=int,default=10000)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    run(args.out,args.n,args.quick)


if __name__=="__main__":
    main()
