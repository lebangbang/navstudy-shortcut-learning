"""Post hoc direction versus magnitude control, matching each local proposal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from .stage11_train import exchange, origin, setup, SEEDS, PROBES, CHECKPOINTS, STEPS, LR, Spec, PLAN
from .stage11_summary import numeric
from .experiments import dump,write_rows
from .spectral_summary import MEASURES,event
from .spectral_network import measure
from .scale_methods import initial_model
from .losses import nll
from .evaluate import Evaluation, ID, ROT, REV
from .world import scenarios
from .statistics import export,paired


def rescale(u,c,method):
    v=u+exchange(u,c)
    ratio=v.norm()/u.norm() if u.norm()>0 else u.new_tensor(1.)
    return (v/ratio if method=="angle" else u*ratio),ratio


def train(out,seed):
    setup()
    dest=out/str(seed)
    dest.mkdir()
    base=origin(seed)
    obs=np.load(base/'log_0.025.npz')
    x,y=map(torch.from_numpy,(obs["obs"],obs["action"]))
    data=np.load(base/"paired.npz")
    order,probe=map(torch.from_numpy,(data["order"],data["probe"]))
    test=Evaluation(scenarios(320,981000+seed),(ID,ROT,REV))
    for method in ("angle","length"):
        model=initial_model(Spec(),x,975000+seed)
        opt=torch.optim.Adam(model.parameters(),lr=LR,foreach=True)
        w=model.net[0].weight
        c=float(model.gain[0])
        logs=np.empty((STEPS,4))
        rows,states=[],{}
        for t in range(STEPS+1):
            if t in PROBES:
                rows.append(dict(seed=seed,method=method,step=t,**measure(model,x,y,probe,test)))
            if t in CHECKPOINTS:
                states[t]={k:v.detach().clone() for k,v in model.state_dict().items()}
            if t==STEPS:
                break
            i=order[t]
            loss=nll(model(x[i]),y[i]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            before=w.detach().clone()
            opt.step()
            with torch.no_grad():
                u=w-before
                v,ratio=rescale(u,c,method)
                w.copy_(before+v)
                logs[t]=loss.item(),u.norm().item(),ratio.item(),(w-before).norm().item()
        assert np.isfinite(logs).all()
        np.save(dest/(method+".npy"),logs)
        torch.save(states,dest/(method+".pt"))
        write_rows(dest/(method+".csv"),rows)


def main(root,workers):
    out=root/"norm"
    out.mkdir(exist_ok=False)
    dump(out/"config.json",dict(plan_sha256=sha256(PLAN.with_name("stage11-norm-plan.md").read_bytes()).hexdigest(),
        columns=["nll","proposed_norm","ratio","applied_norm"],seeds=SEEDS,workers=workers))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(train,out,s) for s in SEEDS]
        for f in jobs:
            f.result()
    metrics=("first","ood","S650","rotate650","reverse650","S_end","normal650")
    rows=[]
    for s in SEEDS:
        for m in ("adam","angle","length","double"):
            path=out/str(s)/(m+".csv") if m in ("angle","length") else root/str(s)/"0.025"/m/"trace.csv"
            curve=list(numeric(path))
            first=event(curve)["first"]
            ood=next((r["step"] for r in curve if min(r["rotate"],r["reverse"])>=.95),"")
            t=next(r for r in curve if r["step"]==650)
            rows.append(dict(seed=s,method=m,first=first,ood=ood,S650=t["S"],rotate650=t["rotate"],
                             reverse650=t["reverse"],S_end=curve[-1]["S"],normal650=t["id"]))
    export(out,"results",rows,("method",),metrics)
    differences=list(paired(rows,("seed",),"method",[(m,n) for m,n in
        (("adam","angle"),("adam","length"),("adam","double"),("length","angle"))],metrics))
    export(out,"paired",differences,("contrast",),metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    main(args.root,args.workers)
