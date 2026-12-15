"""One-factor ladder on the original unaugmented logs."""
import math
from time import perf_counter
import numpy as np
import torch
from .design import Spec, CHECKPOINTS
from .evaluate import Evaluation, ID, ROT, REV
from .experiments import write_rows
from .losses import nll
from .scale_methods import initial_model
from .spectral_network import PROBES, STEPS, measure
from .spectral_summary import event
from .stage10_replay import origin, setup, run_jobs, cli
from .world import scenarios

METHODS=("linear_GD","mlp_GD","mlp_Adam","fixed_Adam","learned_Adam")


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w=torch.nn.Parameter(torch.zeros(2,4))
    def forward(self,x):
        mu=.15*x[:,:2]@self.w[:,:2].T+x[:,2:]@self.w[:,2:].T
        return mu, torch.full_like(mu,math.log(.1))
    def act(self,x,noise=None):
        return self(x)[0].tanh()


def loss_value(method,pred,y,z):
    mu,ell=pred
    if method=="learned_Adam":
        return nll((mu,ell),y).mean()
    if method=="fixed_Adam":
        return .01*nll((mu,torch.full_like(ell,math.log(.1))),y).mean()
    return .5*(mu-z).square().sum(1).mean()


def controls(out,seed):
    setup()
    folder=out/str(seed)
    folder.mkdir()
    data=np.load(origin(seed)/"log_0.025.npz")
    x,y=map(torch.from_numpy,(data["obs"],data["action"]))
    z=torch.atanh(y.clamp(-1+1e-6,1-1e-6))
    probe=torch.from_numpy(np.load(origin(seed)/"paired.npz")["probe"])
    evaluator=Evaluation(scenarios(320,972000+seed),(ID,ROT,REV))
    records,events=[],[]
    for method in METHODS:
        model=Linear() if method=="linear_GD" else initial_model(Spec(lam=0.),x,975000+seed)
        lr={"linear_GD":.1,"mlp_GD":.03}.get(method,.003)
        opt=(torch.optim.SGD(model.parameters(),lr=lr) if method.endswith("GD")
             else torch.optim.Adam(model.parameters(),lr=lr,foreach=True))
        path,states,loss=[],{},[]
        elapsed=0.
        for t in range(STEPS+1):
            if t in PROBES:
                stats=measure(model,x,y,probe,evaluator)
                with torch.no_grad():
                    mu,ell=model(x)
                    if method!="learned_Adam":
                        stats["train_nll"]=float(nll((mu,torch.full_like(mu,math.log(.1))),y).mean())
                        stats["sym_kl"]=float(.5*((model(torch.cat((probe,probe),1))[0]-
                                   model(torch.cat((probe,-probe),1))[0])/.1).square().sum(1).mean())
                    stats["rmse"]=float((mu-z).square().mean().sqrt())
                path.append(dict(seed=seed,method=method,step=t,inputs=len(x)*t,seconds=elapsed,**stats))
                if t in CHECKPOINTS:
                    states[t]={k:v.detach().clone() for k,v in model.state_dict().items()}
            if t==STEPS:
                break
            start=perf_counter()
            objective=loss_value(method,model(x),y,z)
            loss.append(objective.item())
            if not math.isfinite(loss[-1]):
                break
            opt.zero_grad(set_to_none=True)
            objective.backward()
            opt.step()
            elapsed+=perf_counter()-start
        records.extend(path)
        events.append(dict(seed=seed,method=method,lr=lr,rows=len(x),steps=t,inputs=t*len(x),
                           seconds=elapsed,finite=int(t==STEPS),**event(path)))
        torch.save(states,folder/(method+".pt"))
        np.save(folder/(method+".npy"),np.array(loss))
        write_rows(folder/"paths.csv",records)
        write_rows(folder/"events.csv",events)
        print(seed,method,t,round(elapsed,2),flush=True)


if __name__=="__main__":
    args=cli(controls)
    run_jobs(controls,args.out,args.workers,args.seeds)
