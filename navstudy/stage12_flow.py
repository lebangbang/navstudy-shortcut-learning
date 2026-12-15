"""Straight conditional flow in latent action space. tau is not environment time."""
import torch
from torch import nn

from .world import DEFAULT

K = DEFAULT.expert_gain
SIG = DEFAULT.expert_noise
N = 16


class Flow(nn.Module):
    def __init__(self, c=.15):
        super().__init__()
        self.register_buffer("gain", torch.tensor([c, c, 1., 1.]))
        self.net = nn.Sequential(nn.Linear(7,48),nn.Tanh(),nn.Linear(48,48),
                                 nn.Tanh(),nn.Linear(48,2))

    def forward(self, obs, z, t):
        if not torch.is_tensor(t):
            t = z.new_full((len(z),1),t)
        return self.net(torch.cat((obs*self.gain,z,t),1))


def oracle(x,z,t):
    d=(1-t)**2+(SIG*t)**2
    return K*x+((SIG**2*t-(1-t))/d)*(z-t*K*x)


def exact_path(x,source,t):
    return t*K*x+((1-t)**2+(SIG*t)**2)**.5*source


def integrate(field,obs,z,steps=N):
    h=1./steps
    for i in range(steps):
        mid=z+.5*h*field(obs,z,i*h)
        z=z+h*field(obs,mid,(i+.5)*h)
    return z


@torch.no_grad()
def partials(model,obs,z,t,true_channel=False):
    # Independent analytic Jacobians for the two tanh layers. Columns [m,z].
    a,_,b,_,d=model.net
    w=torch.cat((obs*model.gain,z,z.new_full((len(z),1),t)),1)
    u=a(w).tanh()
    v=b(u).tanh()
    r=(d.weight[None,:,:]*(1-v.square())[:,None,:]) @ b.weight
    r=r*(1-u.square())[:,None,:]
    g=r @ a.weight[:,2:6]
    b_phys=(r @ a.weight[:,:2])*model.gain[:2] if true_channel else g[:,:,:2]
    return d(v),g[:,:,2:],b_phys


@torch.no_grad()
def variation(model,obs,z,steps=N,true_channel=False):
    """Track eight time-local sources of terminal marker sensitivity in parallel.

    Block j measures changing m (or physical x if true_channel) only in interval j. All existing perturbations
    continue to propagate even outside j. Sum of blocks = full discrete Jacobian.
    """
    assert steps%8==0
    h=1./steps
    blocks=z.new_zeros((len(z),2,16))
    direct=z.new_zeros((len(z),2,2))
    track=[z]
    for i in range(steps):
        j=i*8//steps
        sl=slice(2*j,2*j+2)
        v,a,b=partials(model,obs,z,i*h,true_channel)
        mid=blocks+.5*h*(a @ blocks)
        mid[:,:,sl]+=.5*h*b
        u,am,bm=partials(model,obs,z+.5*h*v,(i+.5)*h,true_channel)
        blocks+=h*(am @ mid)
        blocks[:,:,sl]+=h*bm
        direct+=h*bm
        z=z+h*u
        if (i+1)%(steps//8)==0:
            track.append(z)
    return z,blocks.reshape(len(z),2,8,2).transpose(1,2),direct,torch.stack(track,1)


def endpoints(x,z):
    return torch.cat([torch.cat([x,x],1),torch.cat([x,-x],1)]),z.repeat(2,1)


def early_share(blocks):
    a,b=[s.sum(1).norm() for s in blocks.chunk(2,dim=1)]
    return float(a/(a+b))
