"""Stage 11: paired post-Adam interventions. The old logs are read-only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .augment import replace_marker
from .design import SEEDS, VALIDATION_SEEDS, Spec, BATCH, LR, CHECKPOINTS
from .data import expert_log
from .evaluate import Evaluation, ID, ROT, REV
from .experiments import dump, write_rows
from .losses import nll
from .scale_methods import initial_model
from .spectral_network import design, STEPS, PROBES, measure
from .stage10_replay import setup, origin
from .train import batches
from .world import DEFAULT, scenarios

SIGMAS = (0., .0125, .025, .05)
METHODS = dict(adam=1., drop=0., half=.5, boost=1.5, double=2., sgd=1., aug=1., aug2=2.)
RATES = (.0003, .001, .003, .01)
PLAN = Path(__file__).resolve().parents[1]/"docs/stage11-plan.md"


def exchange(w,c):
    """Euclidean projection, acting only on the first-layer matrix."""
    d = (w[..., :2] - c*w[..., 2:])/(1+c*c)
    return torch.cat((d, -c*d), -1)


@torch.no_grad()
def intervene(w, before, alpha, c):
    if alpha != 1:
        w.add_(exchange(w-before,c), alpha=alpha-1)


def update(model,opt,batch,label,alpha):
    loss=nll(model(batch),label).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    w=model.net[0].weight
    old=w.detach().clone() if alpha!=1 else None
    opt.step()
    if alpha!=1:
        intervene(w,old,alpha,float(model.gain[0]))
    return loss.item()


def pilot(seed,lr):
    setup()
    tr=expert_log(320,982000+seed,DEFAULT)
    va=expert_log(320,983000+seed,DEFAULT)
    x,y,u,v=map(torch.from_numpy,(tr.obs,tr.action,va.obs,va.action))
    model=initial_model(Spec(),x,975000+seed)
    opt=torch.optim.SGD(model.parameters(),lr=lr)
    order=batches(x,STEPS,974000+seed)
    score=[]
    for t,idx in enumerate(order,1):
        update(model,opt,x[idx],y[idx],1.)
        if t in (650,STEPS):
            with torch.no_grad():
                score.append(nll(model(u),v).mean().item())
    return dict(seed=seed,lr=lr,nll650=score[0],nll2600=score[1],score=float(np.mean(score)))


def fit(out,seed,sigma,method,sgd_lr):
    setup()
    alpha=METHODS[method]
    aug=method.startswith('aug')
    base=origin(seed)
    folder=out/str(seed)/f"{sigma:g}"/method
    folder.mkdir(parents=True,exist_ok=False)
    with np.load(base/"paired.npz") as pair:
        order=torch.from_numpy(pair["order"])
        probe=torch.from_numpy(pair["probe"])
    test=Evaluation(scenarios(320,981000+seed),(ID,ROT,REV))
    with np.load(base/f"log_{sigma:g}.npz") as log:
        obs,act=map(torch.from_numpy,(log["obs"],log["action"]))
    model=initial_model(Spec(noise=sigma),obs,975000+seed)
    opt=(torch.optim.SGD(model.parameters(),lr=sgd_lr) if method=="sgd"
         else torch.optim.Adam(model.parameters(),lr=LR,foreach=True,weight_decay=0.))
    rng=torch.Generator().manual_seed(976000+seed)
    ids=torch.arange(BATCH//2)
    tag=dict(seed=seed,sigma=sigma,method=method,alpha=alpha,p=.5 if aug else 0.)
    ref=method in ("adam","aug")
    if ref:
        j=design().index((.15,sigma,tag["p"],0.))
        source=torch.load(base/f"fit{j:02}.pt",weights_only=True)["states"]
    # At reference checkpoints retain the complete pre/post-update parameter pair.
    loss=np.empty(STEPS)
    records,states,after=[],{},{}
    train_seconds=0.
    start=perf_counter()
    for t in range(STEPS+1):
        if t in PROBES:
            res=measure(model,obs,act,probe,test)
            records.append(dict(**tag,step=t,inputs=t*BATCH,**res))
            if ref or t in CHECKPOINTS or (sigma==0 and not aug):
                states[t]={k:v.detach().clone() for k,v in model.state_dict().items()}
            if ref and t in CHECKPOINTS:
                assert all(torch.equal(v,source[t][k]) for k,v in states[t].items())
        if t==STEPS:
            break
        begin=perf_counter()
        x,y=obs[order[t]],act[order[t]]
        if aug:
            x=replace_marker(x,ids,rng)
        loss[t]=update(model,opt,x,y,alpha)
        train_seconds+=perf_counter()-begin
        if ref and t in PROBES:
            after[t]=torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
    if ref:
        assert np.array_equal(loss,np.load(base/'loss.npy')[j,:,0])
    assert np.isfinite(loss).all()
    np.save(folder/"loss.npy",loss)
    torch.save(dict(states=states,after=after),folder/"weights.pt")
    write_rows(folder/"trace.csv",records)
    return dict(**tag,lr=opt.param_groups[0]["lr"],train_s=train_seconds,
                wall_s=perf_counter()-start,matched_history=int(ref),steps=STEPS)


def run(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    dump(out/'config.json',dict(seeds=SEEDS,grid=METHODS,sigmas=SIGMAS,c=.15,
         test=981000,validation_train=982000,validation_test=983000,sgd_rates=RATES,
         adam_lr=LR,weight_decay=0,probes=PROBES,batch=BATCH,steps=STEPS,workers=workers,
         torch=str(torch.__version__),numpy=np.__version__,plan_sha256=sha256(PLAN.read_bytes()).hexdigest()))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pilots=[pool.submit(pilot,s,r) for r in RATES for s in VALIDATION_SEEDS]
        rows=[f.result() for f in pilots]
        write_rows(out/"pilot.csv",rows)
        scores=[np.mean([r["score"] for r in rows if r["lr"]==lr]) for lr in RATES]
        assert np.isfinite(scores).any()
        lr=RATES[np.nanargmin(scores)]
        print("SGD",lr,scores,flush=True)
        tasks=[pool.submit(fit,out,s,sig,m,lr) for sig in (.025,0.,.0125,.05)
               for s in SEEDS for m in METHODS]
        done=[]
        for f in tasks:
            done.append(f.result())
            if len(done)%8==0:
                print(len(done),"runs",done[-1],flush=True)
                write_rows(out/"runs.csv",done)
    dump(out/"complete.json",dict(fits=len(done),sgd_lr=lr))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    run(args.out,args.workers)
