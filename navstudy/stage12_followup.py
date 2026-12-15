"""Post hoc control: is late sensitivity specific to the marker?"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from .experiments import write_rows,dump
from .stage10_replay import setup
from .stage12_flow import SIG,early_share,endpoints,variation
from .stage12_train import model_for
from .stage12_diagnostics import data,rms,rel
from .design import SEEDS


def theory(s=SIG):
    t=(np.arange(100000)+.5)/100000
    d=(1-t)**2+(s*t)**2
    b=(1-t)/d
    kernel=b*s/np.sqrt(d)
    total=(-math.log(s)+s*math.pi/2)/(1+s*s)
    return dict(sigma=s,full=1.,direct=total,early=s/math.sqrt(1+s*s),ratio=1/total,
                full_quad=kernel.mean(),early_quad=kernel[:50000].sum()/len(t),direct_quad=b.mean())


def run(root,out):
    setup()
    out.mkdir(parents=True)
    analytic=[theory(s) for s in (.05,.1,.2,1.)]
    for a in analytic:
        assert all(abs(a[k]-a[k+'_quad'])<1e-8 for k in ('direct','full','early'))
    write_rows(out/'analytic.csv',analytic)
    rows=[]
    for seed in SEEDS:
        x,z,_,_=data(seed)
        obs,noise=endpoints(x,z)
        for arm in json.loads((root/'decision.json').read_text())['arms']:
            if not arm.startswith('F'):
                continue
            model=model_for(arm,seed).double()
            weights=torch.load(root/'fits'/str(seed)/arm/'states.pt',weights_only=True)
            for step in (650,1300,2600):
                model.load_state_dict(weights[step])
                tag=dict(seed=seed,step=step,arm=arm)
                for ch,truth in [('x',True),('m',False)]:
                    y,p,d,_=variation(model,obs,noise,true_channel=truth)
                    if not truth:
                        assert torch.equal(y,y0)
                    y0=y
                    j=p.sum(1)
                    tag.update({ch+'_early':early_share(p),ch+'_gain':rel(j,d),ch+'_rms':rms(j)})
                rows.append(tag)
    write_rows(out/'channels.csv',rows)
    dump(out/'complete.json',dict(rows=len(rows),post_hoc=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run(args.root,args.out)

