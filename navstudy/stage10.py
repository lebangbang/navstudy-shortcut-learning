"""Frozen interventions, actual-training and fixed-model Fisher diagnostics."""
from functools import partial
from itertools import product
import numpy as np
import torch
from .design import CHECKPOINTS
from .experiments import read_rows,write_rows
from .losses import nll,kl
from .policy import Policy
from .spectral_network import design,PROBES,STEPS,K
from .stage10_replay import OLD,cli,run_jobs,setup,origin,project
from .stage10_geometry import (inputs,diagnostic,directions,forward,behavior,
                               basis,response,fisher,unit)

SIGMAS=(0.,.00625,.0125,.025,.05,.1)
TAU=(-1.,-.3,-.03,-.001,.001,.03,.3,1.)
CONDITIONS={"clean":(0.,0.,False),"small":(.025,0.,False),"large":(.1,0.,False),
            "replace":(0.,1.,False),"reverse":(0.,0.,True)}


def interventions(model,data,probe,seed,step,active):
    w=model.net[0].weight
    c=float(model.gain[0])
    s0=float(response(model,probe))
    vecs=list(directions(seed,c))
    if active is not None:
        vecs.append(("behavior",0,basis(active,c)))
    y=data[-1]
    for kind,index,v in vecs:
        shifts={tau:float(response(model,probe,w+tau*v))-s0 for tau in TAU}
        for cond,params in CONDITIONS.items():
            obs=inputs(data,*params)
            base,jac=forward(model,obs,jac=True)
            du=(obs*model.gain)@v.T
            derivative=(jac*du[:,None,:]).sum(-1)
            base_loss=nll(base,y).mean()
            for tau in TAU:
                new=forward(model,obs,w+tau*v)
                diff=new[0]-base[0]
                dg=new[1]-base[1]
                rem=diff-tau*derivative[:,:2]
                avg=lambda z:float(z.norm(dim=1).mean())
                yield dict(seed=seed,step=step,kind=kind,index=index,condition=cond,tau=tau,
                    du=avg(du*tau),mean_move=avg(diff),logsd_move=avg(dg),
                    max_change=float(torch.cat((diff,dg),1).abs().max()),
                    sym_kl=float((kl(base,new)+kl(new,base)).mean()/2),
                    dnll=float(nll(new,y).mean()-base_loss),S0=s0,delta_S=shifts[tau],
                    action_move=avg(new[0].tanh()-base[0].tanh()),
                    taylor_rms=float(rem.square().mean().sqrt()),
                    output_rms=float(diff.square().mean().sqrt()),
                    relative=float(rem.norm()/diff.norm()) if diff.norm()>1e-10 else "")


@torch.enable_grad()
def crosscheck(model,data,probe,d,seed,step):
    """Check analytic Jacobian, autograd, central differences, Hessian and Fisher."""
    c=float(model.gain[0])
    w=model.net[0].weight.detach()
    obs=inputs(data,.025)
    y=data[-1]
    base,jac=forward(model,obs,jac=True)
    for label,_,v in [*list(directions(seed,c))[:3],("behavior",0,basis(d,c))]:
        h=1.e-4
        tau=torch.tensor(0.,dtype=torch.double,requires_grad=True)
        def value(t):
            # Independent graph through the actual policy, not the analytic forward.
            return torch.func.functional_call(model,{"net.0.weight":w+t*v},(obs,))
        def grad(f):
            return torch.autograd.grad(f,tau,create_graph=True,retain_graph=True)[0]
        pred,ad=torch.autograd.functional.jvp(value,tau,torch.ones_like(tau))
        derivative=(jac*((obs*model.gain)@v.T)[:,None,:]).sum(-1)
        diff=(torch.cat(value(h),1)-torch.cat(value(-h),1))/(2*h)
        nll_at=lambda t:nll(value(t),y).mean()
        hess=grad(grad(nll_at(tau)))
        hfd=(nll_at(h)+nll_at(-h)-2*nll_at(0.))/h**2
        dm,de=derivative.chunk(2,1)
        a=dm*(-base[1]).exp()
        theoretical=(a.square()+2*de.square()).sum(1).mean()
        # Three-point standard-normal quadrature is exact for the score-square quartic.
        points=np.array([-np.sqrt(3.),0.,np.sqrt(3.)])
        weights=[1/6,2/3,1/6]
        ef=0.
        for i,j in product(range(3),repeat=2):
            z=torch.tensor([points[i],points[j]],dtype=torch.double)
            latent=base[0]+base[1].exp()*z
            mean,ell=pred
            score=(((latent-mean)*(-2*ell).exp())*ad[0]+
                   (((latent-mean)*(-ell).exp()).square()-1)*ad[1]).sum(1)
            ef+=weights[i]*weights[j]*score.square().mean()
        err=((torch.atanh(y)-base[0])*(-base[1]).exp())
        observed=(a*err+(err.square()-1)*de).sum(1).square().mean()
        ds=grad(response(model,probe,w+tau*v))
        yield dict(seed=seed,step=step,kind=label,auto_error=float((derivative-torch.cat(ad,1)).abs().max()),
                   fd_error=float((diff-derivative).abs().max()),hessian=float(hess.detach()),
                   hessian_fd=float(hfd),fisher=float(theoretical),quadrature=float(ef),
                   empirical=float(observed),S_derivative=float(ds.detach()),
                   S_fd=float((response(model,probe,w+h*v)-response(model,probe,w-h*v))/(2*h)))


@torch.no_grad()
def diagnose(out,seed,replay):
    setup()
    dest=out/str(seed)
    dest.mkdir()
    source=origin(seed)
    data=diagnostic(seed)
    probe=torch.from_numpy(np.load(source/"paired.npz")["probe"]).double()
    np.savez(dest/"diagnostic.npz",**dict(zip(("x","noise","replacement","action"),data)))
    model=Policy().double().requires_grad_(False)
    rows,grid,inter,checks=[],[],[],[]
    spec_a,spec_b=[],[]
    metrics={(r["fit"],int(r["step"])):r for r in read_rows(source/"traces.csv")}
    peak=max(PROBES,key=lambda t:float(metrics["fit06",t]["S"]))
    for j,(c,s,p,lam) in enumerate(design()):
        fit=f"fit{j:02}"
        archive=torch.load(source/(fit+".pt"),weights_only=True,map_location="cpu")["states"]
        extra=torch.load(replay/str(seed)/(fit+".pt"),weights_only=True,map_location="cpu")
        assert set(archive).isdisjoint(extra) and sorted([*archive,*extra])==PROBES
        states={**archive,**extra}
        steps=np.load(replay/str(seed)/(fit+".npz"))
        raw=torch.from_numpy(steps["raw"]).double()
        values={key:steps[key] for key in steps.files if key!="raw"}
        obs=inputs(data,s,p)
        for t in PROBES:
            model.load_state_dict(states[t])
            assert not model.shift.any() and abs(float(model.gain[0])-c)<1e-7
            d,norm=behavior(model,probe)
            stats,eig=fisher(model,obs,d)
            other={k:(v[t] if t<STEPS else "") for k,v in values.items()}
            for i,label in enumerate(("grad","update")):
                other[label+"_active"]=float((project(raw[t,i],float(model.gain[0]))[0]*d).sum()) if t<STEPS and d is not None else ""
            rmse=float((model(obs)[0]-K*data[0]).square().mean().sqrt())
            row=metrics[fit,t]
            assert abs(float(response(model,probe))-float(row["S"]))<2e-6
            rows.append(dict(**row,rmse=rmse,s_grad=norm,**stats,**other))
            spec_b.append(eig)
            if fit in ("fit06","fit14") and t in CHECKPOINTS:
                for sig,rate in product(SIGMAS,(0.,.5)):
                    numbers,gvals=fisher(model,inputs(data,sig,rate),d)
                    grid.append(dict(seed=seed,fit=fit,c=c,step=t,sigma=sig,p=rate,**numbers))
                    spec_a.append(gvals)
            if fit=="fit06" and t in {0,20,peak,100,650,2600}:
                inter.extend(interventions(model,data,probe,seed,t,d))
                checks.extend(crosscheck(model,data,probe,d,seed,t))
        print(seed,fit,"diagnosed",flush=True)
    for name,tab in (("fixed",grid),("trained",rows),("interventions",inter),("checks",checks)):
        write_rows(dest/(name+".csv"),tab)
    np.savez_compressed(dest/"spectra.npz",fixed=np.stack(spec_a),trained=np.stack(spec_b))


if __name__=="__main__":
    args=cli(diagnose,True)
    assert (args.replay/"complete.json").exists()
    run_jobs(partial(diagnose,replay=args.replay),args.out,args.workers,args.seeds)
