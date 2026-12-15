"""Additional paired diagnostics and right-censored process threshold summaries."""

import argparse
from collections import defaultdict
from math import sqrt
from pathlib import Path

from .experiments import read_rows, write_rows
from .stage8_train import numeric
from .statistics import export, paired, summarize


def run(root):
    frozen=root/"stage8_frozen"
    train=root/"stage8_train"
    text={"regime","method","shift","fit","mode"}
    endpoints=[numeric(r,text) for r in read_rows(frozen/"endpoints.csv")]
    pairs=[("BC",m) for m in ("Augment","Oracle","Compensate","Standardize")]
    metrics=("success","distance","first_progress","early_cosine")
    export(frozen,"paired_methods",list(paired(endpoints,("seed","mode","shift","horizon"),
        "method",pairs,metrics)),("mode","shift","horizon","contrast"),metrics)
    fixed=[numeric(r,text) for r in read_rows(frozen/"fixed_state.csv")]
    measures=("action_l2","sym_kl","action_physical_marker","action_physical_true")
    export(frozen,"paired_fixed_state",list(paired(fixed,("seed","shift"),"method",pairs,measures)),
           ("shift","contrast"),measures)
    # Conditional scene-level Wilson interval, evaluated separately for every fixed trained policy.
    z=1.959963984540054
    working=[]
    for r in endpoints:
        n=320
        s=r["success"]
        center=(s+z*z/(2*n))/(1+z*z/n)
        length=z*sqrt(s*(1-s)/n+z*z/(4*n*n))/(1+z*z/n)
        working.append(dict(seed=r["seed"],method=r["method"],mode=r["mode"],shift=r["shift"],
                            horizon=r["horizon"],n_starts=n,success=s,
                            wilson_low=max(0.,center-length),wilson_high=min(1.,center+length)))
    write_rows(frozen/"per_policy_scene_intervals.csv",working)
    paths=defaultdict(lambda:defaultdict(dict))
    for r in read_rows(train/"process_paths.csv"):
        paths[int(float(r["seed"])),r["regime"],r["method"]][int(float(r["step"]))][r["shift"]]=float(r["success"])
    thresholds=[]
    for (seed,regime,method),grid in paths.items():
        step=next((s for s,shifts in sorted(grid.items())
                   if min(shifts["rotate"],shifts["reverse"])>=.95),"")
        thresholds.append(dict(seed=seed,regime=regime,method=method,threshold=.95,
                               max_updates=max(grid),met_threshold=int(step!=""),updates=step,
                               processed=192*step if step!="" else ""))
    write_rows(train/"process_threshold95.csv",thresholds)
    summary=list(summarize(thresholds,("regime","method"),("updates","processed")))
    write_rows(train/"process_threshold95_summary.csv",[
        dict(**r,n_censored=r["n_seeds"]-r["updates_n"]) for r in summary])
    effects=list(paired(thresholds,("seed","regime"),"method",[("low","normal"),("low","matched"),
                                                            ("normal","matched")],("updates","processed")))
    export(train,"process_threshold95_paired",effects,("regime","contrast"),("updates","processed"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    run(p.parse_args().results)


if __name__=="__main__":
    main()

