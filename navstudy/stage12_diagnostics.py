"""Pointwise field errors, propagated sensitivities and finite interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import torch
import numpy as np
from .design import CHECKPOINTS,SEEDS
from .experiments import dump,write_rows
from .stage10_replay import setup
from .stage12_flow import K,SIG,N,oracle,exact_path,integrate,variation,endpoints,early_share
from .stage12_train import model_for,rng
from .world import scenarios


def rms(x):
    return float(x.square().mean().sqrt())


def rel(delta,ref):
    return float(delta.norm()/ref.norm().clamp_min(1e-14))


def data(seed):
    sc=scenarios(256,1230000+seed)
    x=torch.from_numpy(sc.goal-sc.start).double()
    z,eta,jit=torch.randn(3,len(x),2,dtype=x.dtype,generator=rng(1231000+seed))
    return x,z,eta,jit


def oracle_check(x,z):
    rows=[]
    for n in (8,16,32,64,128):
        pred=integrate(oracle,x,z,n)
        ref=exact_path(x,z,1)
        rows.append(dict(n=n,rmse=rms(pred-ref),max_error=float((pred-ref).abs().max())))
    return rows


def finite_difference(model,obs,z,eps=1e-5):
    cols=[]
    for i in (2,3):
        diff=torch.zeros_like(obs)
        diff[:,i]=eps
        cols.append((integrate(model,obs+diff,z)-integrate(model,obs-diff,z))/(2*eps))
    return torch.stack(cols,-1)


def error_row(z,j,d,fd,blocks):
    scale=(1-z.tanh().square())[:,:,None]
    early,late=[p.sum(1) for p in blocks.chunk(2,dim=1)]
    return dict(full_rms=rms(j),direct_rms=rms(d),feedback_rms=rms(j-d),
        direct_relative=rel(d-j,j),gain=rel(j,d),action_full=rms(j*scale),
        action_direct=rms(d*scale),action_relative=rel((d-j)*scale,j*scale),
        fd_relative=rel(fd-j,j),fd_max=float((fd-j).abs().max()),
        early_rms=rms(early),late_rms=rms(late),early_share=early_share(blocks),
        cosine=float((early*late).sum()/(early.norm()*late.norm()).clamp_min(1e-14)))


@torch.no_grad()
def diagnose(job):
    root,out,seed,arm=job
    setup()
    model=model_for(arm,seed).double()
    weights=torch.load(root/'fits'/str(seed)/arm/'states.pt',weights_only=True)
    folder=out/str(seed)/arm
    folder.mkdir(parents=True)
    x,z,eta,jitter=data(seed)
    obs,e=endpoints(x,z)
    b=len(x)
    tables={k:[] for k in ('local','times','finite','solver')}
    raw={}
    for step in CHECKPOINTS:
        model.load_state_dict(weights[step])
        tag=dict(seed=seed,arm=arm,step=step)
        final,parts,direct,track=variation(model,obs,e)
        j=parts.sum(1)
        fd=finite_difference(model,obs,e)
        assert (fd-j).abs().max()<1e-6
        for mode,sl in [('both',slice(None)),('id',slice(b)),('rev',slice(b,None))]:
            tables['local'].append(dict(**tag,point=mode,
                **error_row(final[sl],j[sl],direct[sl],fd[sl],parts[sl])))
        raw[f'Jparts{step}']=parts.numpy()
        raw[f'direct{step}']=direct.numpy()
        raw[f'path{step}']=track.numpy()
        raw[f'fd{step}']=fd.numpy()
        # Common teacher-interpolated z for all observation interventions.
        for q in range(8):
            t=(q+.5)/8
            zt=(1-t)*z+t*(K*x+SIG*eta)
            xd=torch.cat((x,x+.025*jitter),1)
            v=model(xd,zt,t)
            other=model(torch.cat((x,-x+.025*jitter),1),zt,t)
            ref=oracle(x,zt,t)
            path_ref=exact_path(x,z,(q+1)/8)
            tables['times'].append(dict(**tag,bin=q,tau=t,field_id=rms(v-ref),
                field_reverse=rms(other-ref),field_flip=rms(other-v),
                path_id=rms(track[:b,q+1]-path_ref),path_reverse=rms(track[b:,q+1]-path_ref),
                term_rms=rms(parts[:,q]),local_id=rms(parts[:b,q]),local_rev=rms(parts[b:,q])))
        # A finite path from m=x to m=-x changes neither the true state nor z0.
        for u in (.0001,.1,.5,1.):
            dm=-2*u*x
            new=integrate(model,torch.cat((x,x+dm),1),z)
            diff=new-final[:b]
            action=new.tanh()-final[:b].tanh()
            mult=1-final[:b].tanh().square()
            full=(j[:b] @ dm.unsqueeze(-1)).squeeze(-1)
            approx=(direct[:b] @ dm.unsqueeze(-1)).squeeze(-1)
            tables['finite'].append(dict(**tag,fraction=u,delta=rms(diff),action=rms(action),
                full_abs=rms(full-diff),direct_abs=rms(approx-diff),
                full_rel=rel(full-diff,diff),direct_rel=rel(approx-diff,diff),
                action_full=rel(mult*full-action,action),action_direct=rel(mult*approx-action,action)))
        if step in (650,2600):
            sol={N:(final,j)}
            for n in (8,32,64):
                a,p,_,_=variation(model,obs,e,n)
                sol[n]=a,p.sum(1)
            for n,(a,p) in sorted(sol.items()):
                tables['solver'].append(dict(**tag,n=n,rmse64=rms(a-sol[64][0]),
                    bounded64=rms(a.tanh()-sol[64][0].tanh()),jrel64=rel(p-sol[64][1],sol[64][1])))
    for name,rows in tables.items():
        write_rows(folder/f'{name}.csv',rows)
    np.savez_compressed(folder/'propagation.npz',**raw)
    return arm


def run(root,out,workers):
    setup()
    out.mkdir(parents=True)
    arms=[k for k in json.loads((root/'decision.json').read_text())['arms'] if k.startswith('F')]
    dump(out/'config.json',dict(arms=arms,seed_offsets=[1230000,1231000],size=256,
        fd_eps=1e-5,dtype='float64',steps=N,checkpoints=CHECKPOINTS,workers=workers))
    checks=[]
    for s in SEEDS:
        x,z,eta,jitter=data(s)
        np.savez_compressed(out/f'input{s}.npz',x=x.numpy(),z=z.numpy(),eta=eta.numpy(),jitter=jitter.numpy())
        checks.extend(dict(seed=s,**r) for r in oracle_check(x,z))
    write_rows(out/'oracle.csv',checks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,arm in enumerate(pool.map(diagnose,[(root,out,s,a) for a in arms for s in SEEDS]),1):
            if i%5==0:
                print(i,arm,flush=True)
    dump(out/'complete.json',dict(fits=len(arms)*len(SEEDS)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    run(args.root,args.out,args.workers)

