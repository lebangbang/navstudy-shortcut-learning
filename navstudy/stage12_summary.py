"""Per-training-seed summaries and within-seed contrasts, without imputing censored times."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev
from math import isfinite
import json
from .experiments import read_rows,write_rows,dump
from .design import SEEDS

KEYS=dict(trace=['step'],checks=['step'],robust=['step','grid','n'],events=[],
          local=['step','point'],times=['step','bin','tau'],finite=['step','fraction'],
          solver=['step','n'],channels=['step'],runs=[])
CONTRASTS=[('G_low','G_normal'),('F_low','F_normal'),('G_uniform','G_low'),
           ('F_uniform','F_low'),('F_normal','G_normal'),('F_low','G_low'),
           ('F_uniform','G_uniform'),('F_early','F_uniform'),('F_late','F_uniform'),
           ('F_late','F_early'),('F_early','F_low'),('F_late','F_low')]


def collect(root,name,arms):
    path={'events':'eval/events.csv','channels':'followup/channels.csv','runs':'runs.csv'}
    if name in path:
        return read_rows(root/path[name])
    data=[]
    ev=name in ('trace','checks','robust')
    for arm in arms:
        if not ev and not arm.startswith('F'):
            continue
        for s in SEEDS:
            data.extend(read_rows(root/('eval' if ev else 'diag')/str(s)/arm/(name+'.csv')))
    return data


def moments(rows,fields):
    out={}
    for f in fields:
        vals=[float(r[f]) for r in rows if r[f]!='']
        assert all(isfinite(t) for t in vals)
        out[f+'_n']=len(vals)
        out[f+'_mean']=mean(vals) if vals else ''
        out[f+'_sd']=stdev(vals) if len(vals)>1 else ''
    return out


def summary(root,out):
    out.mkdir(parents=True)
    arms=json.loads((root/'decision.json').read_text())['arms']
    for name,keys in KEYS.items():
        data=collect(root,name,arms)
        write_rows(out/(name+'.csv'),data)
        fields=[f for f in data[0] if f not in keys+['seed','arm','status']]
        groups=defaultdict(lambda:defaultdict(dict))
        for r in data:
            g=groups[tuple(r[f] for f in keys)][r['arm']]
            assert int(r['seed']) not in g
            g[int(r['seed'])]=r
        means,pairs,comp=[],[],[]
        for key,arms_data in groups.items():
            tag=dict(zip(keys,key))
            for arm,group in arms_data.items():
                assert set(group)==set(SEEDS)
                means.append(dict(arm=arm,**tag,**moments(list(group.values()),fields)))
            for left,right in CONTRASTS:
                if not {left,right}<=set(arms_data):
                    continue
                info=dict(left=left,right=right,**tag)
                deltas=[]
                for seed in SEEDS:
                    a,b=arms_data[left][seed],arms_data[right][seed]
                    diff={f:float(a[f])-float(b[f]) if a[f] and b[f] else '' for f in fields}
                    if name=='runs' and left[0]!=right[0]:
                        diff['mean_last100']=''  # Different training objectives
                    deltas.append(diff)
                    pairs.append(dict(seed=seed,**info,**diff))
                comp.append(dict(**info,**moments(deltas,fields)))
        for suffix,table in [('_summary',means),('_paired',pairs),('_contrasts',comp)]:
            write_rows(out/(name+suffix+'.csv'),table)
    dump(out/'complete.json',dict(arms=arms,seeds=SEEDS,keys=KEYS,contrasts=CONTRASTS))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    summary(args.root,args.out)

