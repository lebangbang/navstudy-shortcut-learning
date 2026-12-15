"""First-layer orthogonal coordinates and conditional model Fisher in float64."""
import math
import numpy as np
import torch
from torch.nn import functional as fn
from .world import scenarios
from .data import expert_action
from .spectral_network import K


def diagnostic(seed):
    state=scenarios(256,981000+seed)
    x=(state.goal-state.start).astype(np.float64)
    rng=np.random.default_rng(982000+seed)
    noise=rng.normal(size=x.shape)
    replacement=rng.uniform(-1,1,x.shape)+.025*rng.normal(size=x.shape)
    action=expert_action(x,rng.normal(size=x.shape))
    return tuple(torch.from_numpy(v) for v in (x,noise,replacement,action))


def inputs(data,sigma=0.,p=0.,reverse=False):
    x,noise,z,_=data
    m=(-x if reverse else x)+sigma*noise
    n=round(len(x)*p)
    m[:n]=z[:n]
    return torch.cat((x,m),1)


def unit(w):
    return w/w.norm()


def basis(d,c,exchange=True):
    return torch.cat((d,-c*d) if exchange else (c*d,d),dim=1)/math.hypot(1,c)


def directions(seed,c):
    rng=np.random.default_rng(983000+seed)
    for i in range(3):
        d=unit(torch.from_numpy(rng.normal(size=(48,2))))
        yield "exchange",i,basis(d,c)
        yield "common",i,basis(d,c,False)
        yield "random",i,unit(torch.from_numpy(rng.normal(size=(48,4))))


def forward(model,obs,weight=None,jac=False):
    """Output (mu, ell) and optionally its 4 x 48 derivative with respect to u1."""
    a,b,d=model.net[0],model.net[2],model.net[4]
    u=fn.linear(obs*model.gain,a.weight if weight is None else weight,a.bias)
    h=u.tanh()
    j=b(h).tanh()
    mu,pre=d(j).chunk(2,1)
    q=pre.tanh()
    out=(mu,-1.6+1.55*q)
    if not jac:
        return out
    deriv=(d.weight[None,:,:]*(1-j.square())[:,None,:])@b.weight
    deriv=deriv*(1-h.square())[:,None,:]
    mult=torch.cat((torch.ones_like(mu),1.55*(1-q.square())),1)
    return out,deriv*mult[:,:,None]


def response(model,x,weight=None):
    plus=forward(model,torch.cat((x,x),1),weight)[0]
    minus=forward(model,torch.cat((x,-x),1),weight)[0]
    return (plus-minus).norm()/(2*K*x.norm())


def behavior(model,x):
    """Analytic U_ex^T grad S. Only the reversed probe contributes."""
    c=float(model.gain[0])
    plus=model(torch.cat((x,x),1))[0]
    (minus,_),jac=forward(model,torch.cat((x,-x),1),jac=True)
    d=(plus-minus)/2
    scale=K*x.norm()
    if d.norm()==0:
        return None,0.
    v=((d[:,:,None]*jac[:,:2,:]).sum(1)).T@x
    grad=-c/math.hypot(1,c)*v/(scale*d.norm())
    return (unit(grad) if grad.norm()>0 else None),float(grad.norm())


def spectrum(g):
    eig=torch.linalg.eigvalsh(g).numpy()
    assert eig[0]>=-1e-12*max(1.,eig[-1])
    positive=eig[eig>0]
    dist=positive/positive.sum() if len(positive) else positive
    stats={"trace":eig.sum(),"mean":eig.mean(),"min":eig[0],"max":eig[-1],
           "erank":float(np.exp(-(dist*np.log(dist)).sum())) if len(dist) else 0.}
    for i,val in zip((10,25,50,75,90),np.quantile(eig,[.1,.25,.5,.75,.9])):
        stats["q"+str(i)]=val
    for digit in (8,10,12):
        stats[f"zero{digit}"]=float(np.mean(eig<=eig[-1]*10.**(-digit)))
    return stats,eig


def blocks(model,obs):
    """Assemble both 96-dimensional Gram blocks, no 2788-square Hessian."""
    c=float(model.gain[0])
    x,m=obs.chunk(2,1)
    (_,ell),jac=forward(model,obs,jac=True)
    weight=torch.cat(((-ell).exp(),torch.full_like(ell,math.sqrt(2))),1)
    features=jac*weight[:,:,None]/math.sqrt(len(obs)*(1+c*c))
    for factor in (c*(x-m), c*c*x+m):
        j=(features[:,:,:,None]*factor[:,None,None,:]).reshape(-1,96)
        yield j.T@j


def fisher(model,obs,d):
    ge,gc=blocks(model,obs)
    stats={}
    spectra=[]
    for label,block in (("ex",ge),("co",gc)):
        numbers,eig=spectrum(block)
        spectra.append(eig)
        stats.update({label+"_"+key:value for key,value in numbers.items()})
    stats["ratio"]=stats["ex_mean"]/stats["co_mean"] if stats["co_mean"] else ""
    stats["kappa"]=float(d.flatten()@ge@d.flatten()) if d is not None else ""
    return stats,np.stack(spectra)
