"""Aggregate within seeds first. Blank times mean no observed event."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .stage11_train import METHODS,SIGMAS
from .stage10_replay import setup,WINDOWS
from .stage11_effect import PARTS
from .design import CHECKPOINTS,SEEDS,BATCH
from .policy import Policy
from .world import scenarios
from .evaluate import Evaluation,ID,ROT,REV
from .experiments import write_rows,read_rows,dump
from .statistics import paired,export
from .spectral_summary import event,MEASURES
from .spectral_network import PROBES

KEY=("sigma","method")
PAIRS=[("adam",m) for m in METHODS if m!="adam"]+[("aug","aug2"),("double","aug2")]


def numeric(path):
    for row in read_rows(path):
        yield {k:(v if k=="method" or v=="" else int(v) if k in ("seed","step","inputs","window") else float(v))
               for k,v in row.items()}


def compare(out,name,rows,measures,at_step=True):
    keys=("sigma","step") if at_step else ("sigma",)
    export(out,name,rows,(*keys,"method"),measures)
    diff=list(paired(rows,("seed",*keys),"method",PAIRS,measures))
    export(out,name+"_pairs",diff,(*keys,"contrast"),measures)


def aggregate(root):
    setup()
    out=root/"stats"
    out.mkdir(exist_ok=False)
    traces,events,fresh,effects,windows=[],[],[],[],[]
    model=Policy()
    for seed in SEEDS:
        dest=root/str(seed)
        scene=scenarios(320,1181000+seed)
        ev=Evaluation(scene,(ID,ROT,REV))
        scans=list(numeric(dest/"effects.csv"))
        effects+=scans
        for s in SIGMAS:
            for m in METHODS:
                base=dest/f"{s:g}"/m
                tag=dict(seed=seed,sigma=s,method=m)
                curve=list(numeric(base/"trace.csv"))
                assert [r["step"] for r in curve]==PROBES
                assert all(all(r[k]==v for k,v in tag.items()) for r in curve)
                traces+=curve
                hit=next((r["step"] for r in curve if min(r["rotate"],r["reverse"])>=.95),"")
                e=event(curve)
                events.append(dict(**tag,**e,ood=hit,ood_met=int(hit!=""),
                                   ood_inputs=hit*BATCH if hit!="" else "",
                                   first_inputs=e["first"]*BATCH if e["first"]!="" else ""))
                states=torch.load(base/"weights.pt",weights_only=True)["states"]
                for t in CHECKPOINTS:
                    model.load_state_dict(states[t])
                    rows=ev.rollout(model)
                    fresh.append(dict(**tag,step=t,**{r["shift"]:r["success"] for r in rows}))
                if m not in ("adam","aug"):
                    continue
                cohort=[r for r in scans if r["sigma"]==s and r["method"]==m]
                assert len(cohort)==len(PROBES)-1
                assert max(abs(row["B"]-ref["S"]**2) for row,ref in zip(cohort,curve))<2e-6
                for lo,hi in WINDOWS:
                    rows=[r for r in cohort if r["window"]==lo]
                    keys=("delta","I_E","I_C","I_R","path_E","path_C","path_R","delete_E","norm_E")
                    vals={k:np.mean([r[k] for r in rows]) for k in keys}
                    vals["mean_abs_remainder"]=np.mean([abs(r["residual"]) for r in rows])
                    vals["mean_abs_change"]=np.mean([abs(r["delta"]) for r in rows])
                    vals["mean_abs_delete_error"]=np.mean([abs(r["I_E"]-r["delete_E"]) for r in rows])
                    vals["E_negative"]=np.mean([r["delete_E"]<0 for r in rows])
                    vals["E_sign_agree"]=np.mean([r["delete_E"]*r["I_E"]>0 for r in rows])
                    windows.append(dict(**tag,window=lo,n_obs=len(rows),**vals))
    compare(out,"traces",traces,MEASURES)
    compare(out,"events",events,("first","sustained","crossed","stable","S_end","ood","ood_met","ood_inputs","first_inputs"),False)
    compare(out,"fresh",fresh,("id","rotate","reverse"))
    export(out,"effects",effects,(*KEY,"step"),("delta","residual","int_residual",*[f"{k}_{j}" for k in
                                                ("I","path","delete","norm") for j in PARTS]))
    export(out,"windows",windows,(*KEY,"window"),tuple(vals))
    raw=list(numeric(root/"theory/reconstruction.csv"))
    export(out,"rebuild",raw,("method","step"),("S_rebuilt","online_S","online_mu_rmse",
          "online_ell_rmse","online_loss_diff","reverse_mu_rmse","reverse_ell_rmse"))
    dump(out/"audit.json",dict(n_fits=len(events),n_traces=len(traces),n_effects=len(effects),
         n_fresh=len(fresh),fresh_seed_base=1181000,
         max_path_error=max(abs(r["int_residual"]) for r in effects),
         max_rebuilt_nll_error=max(abs(r["nll_max"]) for r in raw)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    aggregate(p.parse_args().root)
