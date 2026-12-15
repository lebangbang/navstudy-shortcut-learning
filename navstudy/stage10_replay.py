"""Reconstruct the recorded Adam paths and retain actual first-layer updates."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .augment import replace_marker
from .design import SEEDS, Spec, LR, CHECKPOINTS
from .experiments import dump, read_rows, write_rows
from .losses import nll, l2
from .scale_methods import initial_model
from .spectral_network import design, STEPS, PROBES

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/"results/spectral"
PLAN = ROOT/"docs/stage10-plan.md"
WINDOWS = ((0,100),(100,650),(650,2600))


def origin(seed):
    return OLD/"network/seeds"/str(seed)


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def run_jobs(func, out, workers, seeds=SEEDS):
    out.mkdir(parents=True, exist_ok=False)
    dump(out/"config.json",dict(seeds=seeds,workers=workers,torch=str(torch.__version__),
         numpy=np.__version__,plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
         module=func.__module__,probes=PROBES,grid=design(),windows=WINDOWS))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(func,out,seed) for seed in seeds]
        for job in tasks:
            job.result()
    dump(out/"complete.json",dict(seeds=seeds))


def project(block,c):
    x,m = block[...,:2],block[...,2:]
    den = (1+c*c)**.5
    return ((x-c*m)/den,(c*x+m)/den)


def replay(out,seed):
    setup()
    base=origin(seed)
    dest=out/str(seed)
    dest.mkdir()
    order=torch.from_numpy(np.load(base/"paired.npz")["order"])
    target=np.load(base/"loss.npy")
    audit,windows=[],[]
    for j,(c,s,p,lam) in enumerate(design()):
        fit=f"fit{j:02}"
        source=torch.load(base/(fit+".pt"),weights_only=True,map_location="cpu")
        spec=Spec(**source["spec"])
        log=np.load(base/f"log_{s:g}.npz")
        obs,act=map(torch.from_numpy,(log["obs"],log["action"]))
        model=initial_model(spec,obs,975000+seed)
        opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=0.,foreach=True)
        rng=torch.Generator().manual_seed(976000+seed)
        ids=torch.arange(96)
        w=model.net[0].weight
        records=torch.empty((STEPS,2,48,4))
        loss=np.empty((STEPS,2))
        states={}
        start=perf_counter()
        for t in range(STEPS+1):
            if t in PROBES:
                state={k:v.detach().clone() for k,v in model.state_dict().items()}
                if t in CHECKPOINTS:
                    assert all(torch.equal(state[k],v) for k,v in source["states"][t].items()),(seed,fit,t)
                else:
                    states[t]=state
            if t==STEPS:
                break
            x,y=obs[order[t]],act[order[t]]
            if p:
                x=replace_marker(x,ids,rng)
            likelihood=nll(model(x),y).mean()
            objective=likelihood+.5*lam*l2(model,c,False) if lam else likelihood
            opt.zero_grad(set_to_none=True)
            objective.backward()
            old=w.detach().clone()
            opt.step()
            records[t,0]=w.grad
            records[t,1]=w.detach()-old
            loss[t]=likelihood.item(),objective.item()
        elapsed=perf_counter()-start
        assert np.array_equal(loss,target[j]),(seed,fit,"loss mismatch")
        meta=dict(seed=seed,fit=fit,c=c,sigma=s,p=p,lam=lam)
        audit.append(dict(**meta,n_checks=len(CHECKPOINTS),loss_equal=1,weights_equal=1,wall_s=elapsed))
        torch.save(states,dest/(fit+".pt"))
        norms={}
        for label,b in zip(("ex","co"),project(records.double(),float(model.gain[0]))):
            for i,name in enumerate(("grad","update")):
                norms[name+"_"+label]=b[:,i].flatten(1).norm(dim=1).numpy()
        np.savez(dest/(fit+".npz"),raw=records.numpy(),**norms)
        for a,b in WINDOWS:
            net=project(records[a:b,1].double().sum(0),float(model.gain[0]))
            windows.append(dict(**meta,start=a,end=b,
                 **{k:v[a:b].mean() for k,v in norms.items()},
                 net_ex=net[0].norm().item(),net_co=net[1].norm().item()))
        write_rows(dest/"audit.csv",audit)
        write_rows(dest/"windows.csv",windows)
        print("replay",seed,fit,round(elapsed,2),flush=True)


def cli(func, extra=False):
    parser=argparse.ArgumentParser(description=func.__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    if extra:
        parser.add_argument("--replay",type=Path,required=True)
    return parser.parse_args()


if __name__=="__main__":
    args=cli(replay)
    run_jobs(replay,args.out,args.workers,args.seeds)
