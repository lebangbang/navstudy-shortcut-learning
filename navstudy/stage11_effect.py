"""Signed one-step dependence changes, with independent deletion and path checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import linear
from .stage11_train import SIGMAS, exchange
from .stage10_replay import origin, setup, WINDOWS
from .design import SEEDS
from .spectral_network import K, PROBES
from .experiments import write_rows

PARTS=("E","C","R")
NODES,WEIGHTS=np.polynomial.legendre.leggauss(5)


def energy(v,encoded,den):
    a,b,d,e,f,h=v.split((192,48,2304,48,192,4))
    z=linear(encoded,a.view(48,4),b).tanh()
    z=linear(z,d.view(48,48),e).tanh()
    u,w=linear(z,f.view(4,48)[:2],h[:2]).chunk(2,0)
    return (u-w).square().sum()/den


def split_step(step,c):
    parts=step.new_zeros((3,len(step)))
    parts[0,:192]=exchange(step[:192].view(48,4),c).flatten()
    parts[1,:192]=step[:192]-parts[0,:192]
    parts[2,192:]=step[192:]
    return parts


def effects(v,step,c,encoded,den):
    pieces=split_step(step,c)
    def deriv(t):
        pos=(v+t*step).requires_grad_()
        grad,=torch.autograd.grad(energy(pos,encoded,den),pos)
        return pieces@grad
    d=deriv(0.)
    integ=sum((w/2)*deriv((x+1)/2) for x,w in zip(NODES,WEIGHTS))
    end=energy(v+step,encoded,den)
    prior=energy(v,encoded,den)
    diff=end-prior
    out=dict(B=float(prior),delta=float(diff),residual=float(diff-d.sum()),
             int_residual=float(diff-integ.sum()))
    for i,label in enumerate(PARTS):
        remove=end-energy(v+step-pieces[i],encoded,den)
        out.update({k+"_"+label:float(value) for k,value in
                    (("I",d[i]),("path",integ[i]),("delete",remove),("norm",pieces[i].norm()))})
    return out


def analyze(root,seed):
    setup()
    x=torch.from_numpy(np.load(origin(seed)/"paired.npz")["probe"]).double()
    both=torch.cat((torch.cat((x,x),1),torch.cat((x,-x),1)))
    den=4*K*K*x.square().sum()
    rows=[]
    for s in SIGMAS:
        for method in ("adam","aug"):
            data=torch.load(root/str(seed)/f"{s:g}"/method/"weights.pt",weights_only=True)
            for t in PROBES[:-1]:
                state=data["states"][t]
                v=torch.cat([w.flatten() for key,w in state.items() if key.startswith("net.")]).double()
                c=float(state["gain"][0])
                info=effects(v,data["after"][t].double()-v,c,both*state["gain"],den)
                window=next(lo for lo,hi in WINDOWS if lo<=t<hi)
                rows.append(dict(seed=seed,sigma=s,method=method,step=t,window=window,**info))
    write_rows(root/str(seed)/"effects.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(analyze,args.root,seed) for seed in SEEDS]
        for job in jobs:
            job.result()
