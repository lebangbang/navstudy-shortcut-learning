"""Paired sampled evaluation. No zero-source 'center' is assumed for the flow."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from .design import CHECKPOINTS, SEEDS, BATCH
from .experiments import dump,write_rows
from .spectral_network import PROBES
from .spectral_summary import event
from .stage10_replay import setup
from .stage12_flow import Flow,integrate,K,N,SIG
from .stage12_train import model_for,rng
from .world import scenarios,STEP,RADIUS,HORIZON,MARKER_NOISE

STREAMS=dict(starts=1220000,action=1221000,probe=1222000,source=1223000,
             large_probe=1224000,large_source=1225000,historical=972000)


def sources(seed,size,draws,large):
    sc=scenarios(size,seed+STREAMS['large_probe' if large else 'probe'])
    x=torch.from_numpy(sc.goal-sc.start)
    e=torch.randn((draws//2,size,2),generator=rng(seed+STREAMS['large_source' if large else 'source']))
    return x,torch.cat((e,-e))


def sample(model,obs,z,n):
    if isinstance(model,Flow):
        return integrate(model,obs,z,n)
    mu,ls=model(obs)
    return mu+ls.exp()*z


def strength(mu,x):
    return float((mu[0]-mu[1]).norm()/(2*K*x.norm()))


@torch.no_grad()
def measure(model,x,noise,n=N,save=None):
    size=len(x)
    plus=torch.cat((x,x),1)
    minus=torch.cat((x,-x),1)
    obs=torch.cat((plus,minus)).repeat(len(noise),1)
    e=noise.repeat(1,2,1).reshape(-1,2)
    draws=torch.cat([sample(model,o,g,n) for o,g in zip(obs.split(2048),e.split(2048))])
    latent=draws.reshape(len(noise),2,size,2)
    mu=latent.mean(0)
    act=latent.tanh()
    if save is not None:
        save.append(latent.numpy())
    sd=latent.std(0)
    return dict(S=strength(mu,x),
        coupled_gap=float((act[:,0]-act[:,1]).norm(dim=-1).mean()),
        mean_gap=float((act[:,0].mean(0)-act[:,1].mean(0)).norm(dim=-1).mean()),
        id_rmse=float((mu[0]-K*x).square().mean().sqrt()),
        rev_rmse=float((mu[1]-K*x).square().mean().sqrt()),
        sd_id=float(sd[0].mean()),sd_rev=float(sd[1].mean()),
        sd_gap=float((sd[0]-sd[1]).abs().mean()),sd_err=float((sd[0]-SIG).abs().mean()))


@torch.no_grad()
def rollout(model,scene,noise,n=N,raw=None):
    x=torch.from_numpy(scene.goal-scene.start).repeat(3,1)
    jitter=torch.from_numpy(scene.jitter)
    hit=torch.zeros(len(x),dtype=torch.long)
    for i in range(HORIZON):
        a,b,d=x.chunk(3)
        m=torch.cat((a,torch.stack((-b[:,1],b[:,0]),1),-d))
        obs=torch.cat((x,m+MARKER_NOISE*jitter[i].repeat(3,1)),1)
        action=sample(model,obs,noise[i].repeat(3,1),n).tanh()
        x=torch.where((hit==0)[:,None],x-STEP*action,x)
        hit[(hit==0)&(x.norm(dim=1)<=RADIUS)]=i+1
    if raw is not None:
        raw.append(hit.view(3,-1).numpy())
    return dict(zip(('id','rotate','reverse'),[float((h>0).double().mean()) for h in hit.chunk(3)]))


def evaluate(job):
    root,out,seed,arm=job
    setup()
    folder=out/str(seed)/arm
    folder.mkdir(parents=True)
    weights=torch.load(root/'fits'/str(seed)/arm/'states.pt',weights_only=True)
    model=model_for(arm,seed)
    small=sources(seed,128,8,False)
    large=sources(seed,256,32,True)
    fresh,old=(scenarios(320,seed+STREAMS[k]) for k in ('starts','historical'))
    eps=torch.randn((HORIZON,320,2),generator=rng(seed+STREAMS['action']))
    rows,checks,robust,raw,draws=[],[],[],[],[]
    for t in PROBES:
        model.load_state_dict(weights[t])
        tag=dict(seed=seed,arm=arm,step=t)
        rows.append(dict(**tag,inputs=BATCH*t,**measure(model,*small)))
        if t not in CHECKPOINTS:
            continue
        start=perf_counter()
        rates=rollout(model,fresh,eps,raw=raw)
        elapsed=perf_counter()-start
        checks.append(dict(**tag,**measure(model,*large,save=draws),**rates,
                           calls=2*N if isinstance(model,Flow) else 1,rollout_s=elapsed))
        if t in (650,2600):
            robust.append(dict(**tag,grid='historical',n=N if isinstance(model,Flow) else 0,
                               **rollout(model,old,eps)))
            if isinstance(model,Flow):
                for n in (8,16,32,64):
                    test=rates if n==N else rollout(model,fresh,eps,n)
                    robust.append(dict(**tag,grid='fresh',n=n,**test))
    for k,data in [('trace',rows),('checks',checks),('robust',robust)]:
        write_rows(folder/(k+'.csv'),data)
    np.savez_compressed(folder/'raw.npz',arrivals=np.stack(raw),latent=np.stack(draws))
    return dict(seed=seed,arm=arm,**event(rows))


def run(root,out,workers):
    assert (root/'trained.json').is_file()
    arms=json.loads((root/'decision.json').read_text())['arms']
    out.mkdir(parents=True)
    dump(out/'config.json',dict(streams_add_seed=STREAMS,n=N,solver='explicit midpoint',
        samples=[8,32],sizes=[128,256],navigation=320,checkpoints=CHECKPOINTS,workers=workers))
    for s in SEEDS:
        x,e=sources(s,256,32,True)
        np.savez_compressed(out/f'input{s}.npz',x=x.numpy(),source=e.numpy(),
            **vars(scenarios(320,s+STREAMS['starts'])),
            eps=torch.randn((HORIZON,320,2),generator=rng(s+STREAMS['action'])).numpy())
    events=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(evaluate,[(root,out,s,a) for a in arms for s in SEEDS]):
            events.append(row)
            if len(events)%5==0:
                print(len(events),row['arm'],flush=True)
                write_rows(out/'events.csv',events)
    dump(out/'complete.json',dict(n=len(events)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    args=p.parse_args()
    run(args.root,args.out,args.workers)

