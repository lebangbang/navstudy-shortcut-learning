"""Per-seed events and paired descriptive statistics for the spectral study."""
import argparse
from pathlib import Path
import numpy as np

from .experiments import read_rows, write_rows
from .spectral_network import PROBES, SEEDS, design
from .statistics import export

MEASURES = ("S","signed","gap","sym_kl","train_nll","id","rotate","reverse")
KEYS = ("fit","c","sigma","p","lam")


def event(curve, threshold=.1):
    values = np.array([r["S"] for r in curve])
    steps = [r["step"] for r in curve]
    peak = int(values.argmax())
    below = values<=threshold
    times = [steps[i] for i in range(peak+1,len(steps)) if below[i]]
    sustained = [steps[i] for i in range(peak+1,len(steps)-2) if below[i:].all()]
    active = values[peak]>threshold
    strict_shape = (0<peak<len(steps)-1 and (np.diff(values[:peak+1])>0).all()
                    and (np.diff(values[peak:])<0).all())
    return dict(peak=values[peak],peak_step=steps[peak],S0=values[0],S_end=values[-1],
                rise_fall=int(values[peak]>max(values[0],values[-1])),strict=int(strict_shape),
                status="below" if not active else ("crossed" if times else "censored"),
                first=times[0] if times and active else "",
                sustained=sustained[0] if sustained and active else "",
                crossed=int(active and bool(times)),below=int(not active),
                censored=int(active and not times),stable=int(active and bool(sustained)))


def load_rows(root):
    traces = []
    for seed in SEEDS:
        for row in read_rows(root/"seeds"/str(seed)/"traces.csv"):
            for key in ("seed","step","inputs"):
                row[key] = int(row[key])
            for key in ("c","sigma","p","lam",*MEASURES):
                row[key] = float(row[key])
                assert np.isfinite(row[key])
            traces.append(row)
    return traces


def summarize(root, out):
    traces = load_rows(root)
    out.mkdir(parents=True,exist_ok=False)
    events, differences, ratios, timing = [],[],[],[]
    for seed in SEEDS:
        curves = {}
        for index,key in enumerate(design()):
            curve = [r for r in traces if r["seed"]==seed and r["fit"]==f"fit{index:02}"]
            assert [r["step"] for r in curve]==PROBES
            assert tuple(curve[0][k] for k in KEYS[1:])==key
            entry = dict(seed=seed,**{k:curve[0][k] for k in KEYS},**event(curve))
            events.append(entry)
            curves[key] = ({r["step"]:r for r in curve},entry)
        for key,(rows,ev) in curves.items():
            c,s,p,lam = key
            for typ,base in (("aug-minus-raw",(c,s,0.,lam)),("l2-minus-none",(c,s,p,0.)),
                             ("c0.5-minus-0.15",(.15,s,p,lam))):
                if base==key or base not in curves:
                    continue
                ref = curves[base][1]
                delta = {k:ev[k]-ref[k] if ev[k]!="" and ref[k]!="" else ""
                         for k in ("first","sustained")}
                timing.append(dict(seed=seed,contrast=typ,c=c,sigma=s,p=p,lam=lam,
                    base_fit=ref["fit"],fit=ev["fit"],base_status=ref["status"],
                    status=ev["status"],**delta))
                for step in (650,2600):
                    differences.append(dict(seed=seed,contrast=typ,c=c,sigma=s,p=p,lam=lam,step=step,
                        **{k:rows[step][k]-curves[base][0][step][k] for k in MEASURES}))
            if s>0 and (c,s/2,p,lam) in curves:
                half = curves[c,s/2,p,lam][1]
                valid = bool(half["first"] and ev["first"])
                ratios.append(dict(seed=seed,c=c,sigma=s,p=p,lam=lam,low_status=half["status"],
                    high_status=ev["status"],n_pair=int(valid),
                    ratio=half["first"]/ev["first"] if valid else ""))
    export(out,"traces",traces,(*KEYS,"step"),MEASURES)
    export(out,"events",events,KEYS,("peak","peak_step","S0","S_end","rise_fall","strict",
                                    "first","sustained","crossed","below","censored","stable"))
    export(out,"paired",differences,("contrast","c","sigma","p","lam","step"),MEASURES)
    export(out,"halving",ratios,("c","sigma","p","lam"),("n_pair","ratio"))
    export(out,"timing",timing,("contrast","c","sigma","p","lam"),("first","sustained"))
    write_rows(out/"cost.csv",[r for seed in SEEDS for r in read_rows(root/"seeds"/str(seed)/"runs.csv")])
    print(len(traces),"probes,",len(events),"fits,",len(differences),"paired differences")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    summarize(args.network,args.out)
