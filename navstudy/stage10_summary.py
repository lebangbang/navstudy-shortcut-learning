"""Seed-wise paired comparisons and held-out-seed inverse-curvature prediction."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .experiments import write_rows,read_rows
from .spectral_plots import numeric
from .statistics import export
from .design import SEEDS
from .stage10_replay import origin,OLD,setup
from .stage10_controls import loss_value
from .policy import Policy


def by(rows,*keys):
    return {tuple(r[k] for k in keys):r for r in rows}


def predicted(rows,events):
    observed=by(events,"seed","fit")
    cases=[]
    for row in rows:
        if row["step"]!=100 or row["lam"]:
            continue
        record=observed[row["seed"],row["fit"]]
        if record["below"] or (record["first"] and record["first"]<=100):
            continue
        cases.append({**{k:row[k] for k in ("seed","c","sigma","p","fit","kappa")},
                      "status":record["status"],"first":record["first"]})
    for seed in SEEDS:
        train=[r for r in cases if r["seed"]!=seed and r["first"] and r["kappa"]]
        intercept=np.mean([np.log(r["first"]*r["kappa"]) for r in train])
        constant=np.exp(np.mean([np.log(r["first"]) for r in train]))
        for r in cases:
            if r["seed"]!=seed:
                continue
            pred=np.exp(intercept)/r["kappa"] if r["kappa"] else ""
            valid=bool(r["first"] and pred)
            yield dict(**r,train_n=len(train),A=np.exp(intercept),pred=pred,baseline=constant,
                       error=abs(np.log(pred/r["first"])) if valid else "",
                       base_error=abs(np.log(constant/r["first"])) if valid else "",
                       contradiction=int(pred<=2600) if pred and r["status"]=="censored" else "")


def fixed_equivalence(folder,seed):
    log=np.load(origin(seed)/"log_0.025.npz")
    raw=torch.from_numpy(log["obs"])
    act=torch.from_numpy(log["action"])
    states=[torch.load(folder/(method+".pt"),weights_only=True,map_location="cpu")
            for method in ("mlp_Adam","fixed_Adam")]
    for step,state in states[0].items():
        for precision in ("float32","float64"):
            dtype=getattr(torch,precision)
            model=Policy().to(dtype)
            model.load_state_dict(state)
            x,y=raw.to(dtype),act.to(dtype)
            z=torch.atanh(y.clamp(-1+1e-6,1-1e-6))
            def grad(method):
                loss=loss_value(method,model(x),y,z)
                return torch.cat([g.flatten() for g in torch.autograd.grad(loss,model.parameters())])
            g,h=grad("mlp_Adam"),grad("fixed_Adam")
            yield dict(seed=seed,step=step,precision=precision,max_grad_diff=float((g-h).abs().max()),
                       rel_grad_diff=float((g-h).norm()/g.norm()),
                       trajectory_max_weight_diff=max(float((state[k]-states[1][step][k]).abs().max())
                                                      for k in state))


def paired(rows,metrics,*keys):
    idx=by(rows,"seed","fit",*keys)
    contrasts=[("aug","fit07","fit06"),("scale","fit14","fit06"),
               ("ridge","fit17","fit06"),("aug_l2","fit18","fit17")]
    for i in (0,2,4,8,10,12):
        contrasts.append((f"aug_{i:02}",f"fit{i+1:02}",f"fit{i:02}"))
    for typ,left,right in contrasts:
        for key,a in idx.items():
            if key[1]!=left:
                continue
            b=idx[key[0],right,*key[2:]]
            yield dict(seed=key[0],contrast=typ,**{k:a[k] for k in keys},
                       **{k:a[k]-b[k] if a[k]!="" and b[k]!="" else "" for k in metrics})


def summarize(root,out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    def collect(part,name):
        return [r for s in SEEDS for r in numeric(root/part/str(s)/(name+".csv"))]
    trained=collect("diagnostics","trained")
    fixed=collect("diagnostics","fixed")
    windows=collect("replay","windows")
    interventions=collect("diagnostics","interventions")
    checks=collect("diagnostics","checks")
    control=collect("controls","paths")
    ctrl_events=collect("controls","events")
    events=numeric(OLD/"stats/events.csv")
    assert len(trained)==5985 and len(fixed)==720
    curve=("ex_trace","co_trace","ex_mean","co_mean","kappa","ratio","ex_q50","co_q50",
           "ex_zero8","ex_zero10","ex_zero12","ex_erank","co_erank")
    metrics=(*curve,"S","signed","train_nll","gap","sym_kl","rmse","id","rotate","reverse",
             "grad_ex","grad_co","update_ex","update_co","s_grad","grad_active","update_active")
    wins=("grad_ex","grad_co","update_ex","update_co","net_ex","net_co")
    for r in windows:
        for label in ("grad","update","net"):
            r[label+"_ratio"]=r[label+"_ex"]/r[label+"_co"]
    wins+=("grad_ratio","update_ratio","net_ratio")
    export(out,"trained",trained,("fit","c","sigma","p","lam","step"),metrics)
    export(out,"fixed",fixed,("fit","c","step","sigma","p"),curve)
    export(out,"windows",windows,("fit","start","end"),wins)
    export(out,"paired",list(paired(trained,metrics,"step")),("contrast","step"),metrics)
    export(out,"paired_windows",list(paired(windows,wins,"start","end")),("contrast","start","end"),wins)
    export(out,"controls",control,("method","step"),("S","rmse","train_nll","id","rotate","reverse","seconds","inputs"))
    export(out,"control_events",ctrl_events,("method",),("peak","first","sustained","crossed","S_end","inputs","seconds"))
    ctr=by(control,"seed","method","step")
    pairs=[]
    for a,b in zip(("linear_GD","mlp_GD","mlp_Adam","fixed_Adam"),
                   ("mlp_GD","mlp_Adam","fixed_Adam","learned_Adam")):
        for (seed,m,t),r in ctr.items():
            if m==b:
                pairs.append(dict(seed=seed,contrast=b+"-minus-"+a,step=t,
                    **{k:r[k]-ctr[seed,a,t][k] for k in ("S","rmse","id","rotate","reverse")}))
    export(out,"control_pairs",pairs,("contrast","step"),("S","rmse","id","rotate","reverse"))
    eq=[r for s in SEEDS for r in fixed_equivalence(root/"controls"/str(s),s)]
    write_rows(out/"equivalence.csv",eq)
    write_rows(out/"checks.csv",checks)
    slopes=[]
    for s in SEEDS:
        for c in (.15,.5):
            for t in (0,100,300,650,1300,2600):
                data=[r for r in fixed if r["seed"]==s and r["c"]==c and r["step"]==t
                      and 0<r["sigma"]<=.05 and not r["p"]]
                assert len(data)==4
                def slope(k):
                    return np.polyfit(np.log([r["sigma"] for r in data]),np.log([r[k] for r in data]),1)[0]
                slopes.append(dict(seed=s,c=c,step=t,mean_slope=slope("ex_mean"),active_slope=slope("kappa")))
    export(out,"slopes",slopes,("c","step"),("mean_slope","active_slope"))
    write_rows(out/"interventions.csv",interventions)
    # Average directions inside a seed before any between-seed summaries.
    cells=defaultdict(list)
    fields=("seed","step","kind","condition","tau")
    for r in interventions:
        cells[tuple(r[k] for k in fields)].append(r)
    vals=tuple(k for k in interventions[0] if k not in (*fields,"index"))
    collapsed=[]
    for key,group in cells.items():
        avg={}
        for k in vals:
            v=[r[k] for r in group if r[k]!=""]
            avg[k]=np.mean(v) if v else ""
        collapsed.append(dict(**dict(zip(fields,key)),**avg))
    export(out,"directions",collapsed,fields[1:],vals)
    predictions=list(predicted(trained,events))
    write_rows(out/"prediction.csv",predictions)
    folds=[]
    for s in SEEDS:
        for label in ("all","raw","aug"):
            test=[r for r in predictions if r["seed"]==s and (label=="all" or bool(r["p"])==(label=="aug"))]
            valid=[r for r in test if r["error"]!=""]
            folds.append(dict(seed=s,subset=label,n=len(valid),censored=sum(r["status"]=="censored" for r in test),
                 excluded=sum(not r["kappa"] for r in test),
                 violations=sum(r["contradiction"]==1 for r in test),
                 error=np.mean([r["error"] for r in valid]),baseline=np.mean([r["base_error"] for r in valid])))
    export(out,"folds",folds,("subset",),("error","baseline","n","censored","violations"))
    print("rows",len(trained),len(fixed),len(interventions),len(checks),len(predictions))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    summarize(args.root,args.out)
