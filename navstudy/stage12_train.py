"""Train from fixed expert logs, screening time-specific augmentation before formal fits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from .augment import replace_marker
from .data import expert_log
from .design import SEEDS, VALIDATION_SEEDS, BATCH, CHECKPOINTS, Spec, LR
from .experiments import dump,write_rows
from .losses import nll
from .scale_methods import initial_model
from .spectral_network import STEPS,PROBES,design
from .stage10_replay import setup,origin
from .stage12_flow import Flow,variation,endpoints,early_share
from .train import batches
from .world import DEFAULT,scenarios

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'docs/stage12-plan.md'
BASE=['G_normal','G_low','G_uniform','F_normal','F_low','F_uniform']
EXTRA=['F_early','F_late']


def rng(seed):
    return torch.Generator().manual_seed(seed)


def model_for(name,seed):
    c=1. if name.endswith('normal') else .15
    torch.manual_seed(975000+seed)
    if name.startswith('F'):
        return Flow(c)
    return initial_model(Spec(c=c),torch.zeros(1,4),975000+seed)


def inputs(folder,seed,dev):
    if dev:
        tr=expert_log(320,1210000+seed,DEFAULT)
        tr.save(folder/'log.npz')
        obs=torch.from_numpy(tr.obs)
        order=batches(obs,STEPS,1211000+seed)
        np.save(folder/'order.npy',order.numpy())
        return obs,torch.from_numpy(tr.action),order
    with np.load(origin(seed)/'log_0.025.npz') as log,np.load(origin(seed)/'paired.npz') as pair:
        return tuple(torch.from_numpy(a) for a in (log['obs'],log['action'],pair['order']))


def balanced_times(gen):
    # Randomize which 48 of each half-batch see early times. The same
    # times, base examples and source draws are used across all flow arms.
    keys=torch.rand(2,BATCH//2,generator=gen)
    early=(keys.argsort(1).argsort(1)<BATCH//4).reshape(-1)
    tau=(torch.rand(BATCH,1,generator=gen)+(~early)[:,None].float())*.5
    return tau,early


def fit(job):
    root,seed,name,dev=job
    setup()
    folder=root/str(seed)/name
    folder.mkdir(parents=True,exist_ok=False)
    obs,act,order=inputs(folder,seed,dev)
    assert act.abs().max()<1-1e-6
    model=model_for(name,seed)
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=0.,foreach=True)
    aug,source,time=rng(976000+seed),rng(1212000+seed),rng(1213000+seed)
    mode=name.split('_')[1]
    isflow=name[0]=='F'
    end=1300 if dev else STEPS
    losses=np.empty(end)
    schedule=np.zeros((end,2),np.int16)
    weights={}
    elapsed=0.
    for i in range(end+1):
        if i in PROBES:
            weights[i]={k:v.detach().clone() for k,v in model.state_dict().items()}
        if i==end:
            break
        start=perf_counter()
        x,y=obs[order[i]],act[order[i]]
        if isflow:
            tau,early=balanced_times(time)
            z0=torch.randn(BATCH,2,generator=source)
        if mode in ('uniform','early','late'):
            if mode=='uniform':
                ids=torch.arange(BATCH//2)
            else:
                ids=torch.where(early if mode=='early' else ~early)[0]
            x=replace_marker(x,ids,aug)
            if isflow:
                n=int(early[ids].sum())
                schedule[i]=[n,len(ids)-n]
        if isflow:
            z1=y.atanh()
            pred=model(x,(1-tau)*z0+tau*z1,tau)
            loss=(pred-(z1-z0)).square().mean()
        else:
            loss=nll(model(x),y).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses[i]=loss.item()
        elapsed+=perf_counter()-start
    assert np.isfinite(losses).all()
    np.save(folder/'loss.npy',losses)
    torch.save(weights,folder/'states.pt')
    if isflow:
        np.save(folder/'counts.npy',schedule)
    replay=name in ('G_low','G_uniform')
    if replay:
        j=design().index((.15,.025,.5 if mode=='uniform' else 0.,0.))
        history=torch.load(origin(seed)/f'fit{j:02}.pt',weights_only=True)['states']
        assert np.array_equal(losses,np.load(origin(seed)/'loss.npy')[j,:,0])
        for t in CHECKPOINTS:
            assert all(torch.equal(v,history[t][k]) for k,v in weights[t].items())
    info=dict(seed=seed,arm=name,train_seconds=elapsed,params=sum(p.numel() for p in model.parameters()),
              inputs=end*BATCH,replayed=int(replay),rows=len(obs),mean_last100=float(losses[-100:].mean()))
    if dev:
        sc=scenarios(256,1214000+seed)
        x=torch.from_numpy(sc.goal-sc.start).double()
        obs,z=endpoints(x,torch.randn(x.shape,generator=rng(1215000+seed),dtype=x.dtype))
        model.double()
        for step in (650,1300):
            model.load_state_dict(weights[step])
            blocks=variation(model,obs,z)[1]
            info['early'+str(step)]=early_share(blocks)
    dump(folder/'metadata.json',info)
    return info


def decide(shares):
    if min(shares)>=.65:
        return 'early'
    if max(shares)<=.35:
        return 'late'
    return 'neither'


def run(out,workers):
    out.mkdir(parents=True,exist_ok=False)
    cfg=dict(seeds=SEEDS,development=VALIDATION_SEEDS,base=BASE,optional=EXTRA,lr=LR,optimizer="Adam",
             steps=STEPS,batch=BATCH,weight_decay=0,probes=PROBES,checkpoints=CHECKPOINTS,
             plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),torch=str(torch.__version__),
             numpy=np.__version__,workers=workers,offsets=dict(dev_log=1210000,dev_order=1211000,
             init=975000,replacement=976000,flow_z=1212000,tau=1213000,dev_probe=1214000,dev_z=1215000))
    dump(out/'config.json',cfg)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dev=list(pool.map(fit,[(out/'dev',s,'F_low',True) for s in VALIDATION_SEEDS]))
        write_rows(out/'screen.csv',dev)
        ratios=[r['early'+str(t)] for r in dev for t in (650,1300)]
        flag=decide(ratios)
        arms=BASE+(EXTRA if flag!='neither' else [])
        dump(out/'decision.json',dict(dominant=flag,arms=arms,shares=ratios))
        print('development:',ratios,flag,flush=True)
        runs=[]
        for rec in pool.map(fit,[(out/'fits',s,a,False) for a in arms for s in SEEDS]):
            runs.append(rec)
            if len(runs)%5==0:
                print(len(runs),rec['arm'],flush=True)
        write_rows(out/'runs.csv',runs)
        dump(out/'trained.json',dict(n=len(runs),replayed=sum(r['replayed'] for r in runs)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=5)
    args=ap.parse_args()
    run(args.out,args.workers)

