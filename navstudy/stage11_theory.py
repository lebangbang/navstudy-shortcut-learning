"""Numerical checks of quadratic bounds, idealized allocation and path invariance."""
from pathlib import Path
import argparse
import numpy as np
import torch
from .design import SEEDS, Spec, LR
from .experiments import write_rows
from .scale_methods import initial_model
from .stage10_replay import setup, origin
from .stage11_train import METHODS, exchange, update, PROBES
from .losses import nll
from .spectral_network import K


def allocation(c,a):
    return (1+c-a*c*(1-c))/((1+c)*(1+c*c))


def linear(out):
    bounds,alloc=[],[]
    for c in (.15,.5,1.,2.):
        for s in (.0125,.025,.05):
            h=np.array([[c*c,c],[c,1+s*s]])
            for p in (1.,1/c,1/c**2):
                root=np.diag([np.sqrt(p),1.])
                eig,q=np.linalg.eigh(root@h@root)
                z0=np.linalg.solve(root,[-K/c,0.])
                for t in (0.,1.,50.,1000.,10000.):
                    z=q@(np.exp(-t*eig)*(q.T@z0))
                    bound=np.linalg.norm(z0)*np.exp(-eig[0]*t)
                    assert np.linalg.norm(z)<=bound+1e-11
                    bounds.append(dict(c=c,sigma=s,Pxx=p,t=t,rate=eig[0],norm=np.linalg.norm(z),bound=bound))
        for a in (0.,.5,1.,1.5,2.):
            # Scalar full-batch population loss. Adam epsilon = 0, both moments retained.
            w=np.zeros(2)
            m=np.zeros(2)
            v=np.zeros(2)
            d=np.array([1.,-c])
            for t in range(1,2601):
                g=(w@[c,1]-K)*np.array([c,1])
                m=.9*m+.1*g
                v=.999*v+.001*g*g
                u=-.003*(m/(1-.9**t))/np.sqrt(v/(1-.999**t))
                w+=u+(a-1)*d*(u@d)/(d@d)
            pred=allocation(c,a)
            alloc.append(dict(c=c,method="adam",alpha=a,fit=w@[c,1],true=c*w[0]/K,
                              marker=w[1]/K,theory=pred,error=abs(w[1]/K-pred)))
        w=np.zeros(2)
        for t in range(2600):
            w-=.1*(w@[c,1]-K)*np.array([c,1])
        alloc.append(dict(c=c,method="gd",alpha="",fit=w@[c,1],true=c*w[0]/K,
                          marker=w[1]/K,theory=1/(1+c*c),error=abs(w[1]/K-1/(1+c*c))))
    write_rows(out/"precondition.csv",bounds)
    write_rows(out/"allocation.csv",alloc)


def direct(seed):
    base=origin(seed)
    z=np.load(base/"log_0.npz")
    x,y=map(lambda v:torch.from_numpy(v).double(),(z["obs"],z["action"]))
    assert torch.equal(x[:,:2],x[:,2:])
    order=torch.from_numpy(np.load(base/"paired.npz")["order"])
    obs=torch.cat((x[:,:2],-x[:,:2]),1)
    models=[initial_model(Spec(),x,975000+seed).double() for _ in range(3)]
    opts=[torch.optim.Adam(m.parameters(),lr=LR,foreach=True) for m in models]
    for t in range(101):
        with torch.no_grad():
            ref=models[1](x)
            flip=models[1](obs)[0]
            for a in (0,2):
                pair=models[a](x)
                yield dict(seed=seed,alpha=a,step=t,mu_max=float((ref[0]-pair[0]).abs().max()),
                    ell_max=float((ref[1]-pair[1]).abs().max()),
                    nll_max=float((nll(ref,y)-nll(pair,y)).abs().max()),
                    reverse_mu_rmse=float((flip-models[a](obs)[0]).square().mean().sqrt()))
        if t<100:
            i=order[t]
            for a in range(3):
                update(models[a],opts[a],x[i],y[i],a)


@torch.no_grad()
def reconstruct(root,seed):
    base=root/str(seed)/"0"
    raw=torch.load(base/"adam/weights.pt",weights_only=True)["states"]
    probe=torch.from_numpy(np.load(origin(seed)/"paired.npz")["probe"]).double()
    z=np.load(origin(seed)/"log_0.npz")
    x,y=map(lambda v:torch.from_numpy(v).double(),(z["obs"],z["action"]))
    flip=torch.cat((probe,-probe),1)
    plus=torch.cat((probe,probe),1)
    model=initial_model(Spec(),x,975000+seed).double()
    c=float(model.gain[0])
    for method in ("drop","half","adam","boost","double"):
        a=METHODS[method]
        actual=torch.load(base/method/"weights.pt",weights_only=True)["states"]
        for t in PROBES:
            model.load_state_dict(raw[t])
            ref=model(x)
            rev=model(flip)
            w=model.net[0].weight
            w.add_(exchange(w-raw[0]["net.0.weight"].double(),c),alpha=a-1)
            same=model(x)
            neg=model(flip)
            S=float((model(plus)[0]-neg[0]).norm()/(2*K*probe.norm()))
            model.load_state_dict(actual[t])
            online=model(x)
            yield dict(seed=seed,step=t,method=method,alpha=a,S_rebuilt=S,
                mu_max=float((same[0]-ref[0]).abs().max()),ell_max=float((same[1]-ref[1]).abs().max()),
                nll_max=float((nll(same,y)-nll(ref,y)).abs().max()),
                reverse_mu_rmse=float((neg[0]-rev[0]).square().mean().sqrt()),
                reverse_ell_rmse=float((neg[1]-rev[1]).square().mean().sqrt()),
                online_mu_rmse=float((online[0]-ref[0]).square().mean().sqrt()),
                online_ell_rmse=float((online[1]-ref[1]).square().mean().sqrt()),
                online_loss_diff=float((nll(online,y)-nll(ref,y)).mean()),
                online_S=float((model(plus)[0]-model(flip)[0]).norm()/(2*K*probe.norm())))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    root=parser.parse_args().root
    setup()
    out=root/"theory"
    out.mkdir(exist_ok=False)
    linear(out)
    write_rows(out/"double_train.csv",[r for seed in SEEDS for r in direct(seed)])
    write_rows(out/"reconstruction.csv",[r for seed in SEEDS for r in reconstruct(root,seed)])
