"""Compare two independently produced Stage 12 trees. Ignore timing and archive metadata."""
from pathlib import Path
import argparse
import csv
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]/'results/stage12'


def compare(other):
    if other.resolve()==ROOT.resolve():
        raise ValueError("Use an independently generated run or subset")
    matched=0
    for f in sorted(other.rglob('*')):
        rel=f.relative_to(other)
        if f.suffix not in ('.npy','.pt','.npz','.csv'):
            continue
        ref=ROOT/rel
        if f.suffix=='.pt':
            x,y=[torch.load(p,weights_only=True,map_location='cpu') for p in (ref,f)]
            assert x.keys()==y.keys() and all(x[t].keys()==y[t].keys() and
                all(torch.equal(x[t][k],y[t][k]) for k in x[t]) for t in x),rel
        elif f.suffix=='.npy':
            np.testing.assert_array_equal(np.load(ref),np.load(f))
        elif f.suffix=='.npz':
            with np.load(ref) as x,np.load(f) as y:
                assert set(x)==set(y)
                for k in x:
                    np.testing.assert_array_equal(x[k],y[k])
        else:
            def table(p):
                with p.open(encoding='utf8') as fp:
                    return [{k:v for k,v in row.items() if not k.startswith(('train_seconds','rollout_s'))}
                            for row in csv.DictReader(fp)]
            assert table(f)==table(ref),rel
        matched+=1
    assert matched
    total=sum(f.suffix in ('.npy','.pt','.npz','.csv') for f in ROOT.rglob('*'))
    print(f"{matched}/{total} numerical files matched (wall times excluded).")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('other',type=Path)
    compare(p.parse_args().other)

