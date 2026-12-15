"""Figures generated exclusively from the recorded numerical tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiments import read_rows

NAVY, GREEN, AMBER, RED = "#244f75", "#007568", "#bb720f", "#ac4254"


def pick(rows, **fields):
    return [r for r in rows if all(r[k]==v for k,v in fields.items())]


def numeric(file):
    rows = read_rows(file)
    for row in rows:
        for k,v in row.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
    return rows


def column(rows, key):
    return np.array([r[key] for r in rows])


def axes(left, right):
    fig, pair = plt.subplots(1,2,figsize=(10.2,3.85),layout="constrained")
    for ax,title in zip(pair,(left,right)):
        ax.set_title(title,loc="left",color="#203d4b",fontweight="bold",pad=11)
        ax.grid(alpha=.16)
        ax.set_axisbelow(True)
    return fig, *pair


def save(fig, out, name):
    for ext in ("png","svg"):
        fig.savefig(out/f"{name}.{ext}",dpi=200,metadata={"Date":None})
    plt.close(fig)


def render(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10.5,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":12,"legend.frameon":False,"legend.fontsize":9,
                         "svg.hashsalt":"spectral"})
    linear = root/"linear"
    trajectories = numeric(linear/"trajectories.csv")
    limits = numeric(linear/"limits.csv")
    spectrum = numeric(linear/"spectrum.csv")
    rk = numeric(linear/"rk4.csv")
    traces = numeric(root/"stats/traces_summary.csv")
    events = numeric(root/"stats/events.csv")
    fig,a,b = axes("A   Formation at early times","B   Fixed and shrinking noise")
    curve = pick(trajectories,c=.15,p=0,sigma=.025)
    check = pick(rk,c=.15,p=0,sigma=.025)
    a.plot(column(curve,"t"),column(curve,"S"),color=NAVY,lw=2,label="Analytic solution")
    a.scatter(column(check,"t")[::10],column(check,"numerical")[::10],s=36,
              facecolors="none",edgecolors=AMBER,label="Direct RK4",zorder=3)
    a.set(xlim=(0,30),ylim=(-.025,1.06),xlabel="Gradient-flow time",ylabel="Marker response S")
    a.legend(loc="center right")
    for tag,col,ls,label in [("zero",AMBER,"-","Zero noise"),("diagonal",NAVY,"--","σ = 1/t"),
                              ("fixed",GREEN,"-","Fixed σ = 0.025")]:
        data = pick(limits,c=.15,p=0,path=tag)
        b.semilogx(column(data,"t"),column(data,"S"),ls,color=col,lw=2,label=label)
    b.set(xlabel="Gradient-flow time",ylabel="Marker response S",ylim=(-.025,1.06))
    b.legend(loc="lower left")
    save(fig,out,"flow")
    fig,a,b = axes("A   Time to reach 0.1","B   Curvature with replacement")
    for c,col in zip((.15,.5,1.),(NAVY,GREEN,AMBER)):
        data = [r for r in pick(spectrum,c=c,p=0) if r["sigma"]>0]
        a.loglog(column(data,"sigma"),column(data,"decay_t"),color=col,label=f"c = {c:g}")
        a.scatter(column(data,"sigma"),column(data,"gd_time"),s=30,facecolors="none",edgecolors=col)
    a.set(xlabel="Training noise σ",ylabel="Time (line: flow, circles: GD × 0.1)")
    a.legend(loc="lower left")
    for p,col in zip((0,.01,.1,.5),(NAVY,RED,AMBER,GREEN)):
        data = [r for r in pick(spectrum,c=.15,p=p) if r["sigma"]>0]
        b.loglog(column(data,"sigma"),column(data,"small"),"o-",ms=4,color=col,label=f"p = {p:g}")
    b.set(xlabel="Training noise σ",ylabel="Minimum eigenvalue")
    b.legend(loc="lower right",ncol=2)
    save(fig,out,"rates")
    fig,a,b = axes("A   No marker replacement","B   Replace half the markers")
    for ax,p in ((a,0.),(b,.5)):
        for sigma,col in zip((0,.0125,.025,.05),(RED,AMBER,NAVY,GREEN)):
            series = pick(traces,c=.15,sigma=sigma,p=p,lam=0)
            x,y,sd = (column(series,k) for k in ("step","S_mean","S_sd"))
            ax.plot(x,y,color=col,lw=1.9,label=f"σ = {sigma:g}")
            ax.fill_between(x,y-sd,y+sd,color=col,alpha=.11,lw=0)
        ax.axhline(.1,color=".32",ls=":",lw=1.2)
        ax.set(xlim=(0,2600),ylim=(-.015,1.09),xlabel="Adam updates",ylabel="Network response S")
    b.legend(loc="upper right")
    save(fig,out,"network")
    fig,a,b = axes("A   First post-peak crossing","B   Endpoint and regularization")
    levels = [0,.00625,.0125,.025,.05,.1,.2]
    for p,offset,col,label in [(0,-.11,NAVY,"BC"),(.5,.11,GREEN,"50% replacement")]:
        for i,sigma in enumerate(levels):
            data = pick(events,c=.15,p=p,lam=0,sigma=sigma)
            for j,r in enumerate(data):
                observed = r["status"]=="crossed"
                a.scatter(i+offset+.033*(j-2),r["first"] if observed else 2600,
                          marker="o" if observed else "^",s=21,color=col,alpha=.85)
        a.scatter([],[],s=22,color=col,label=label)
    a.scatter([],[],s=25,color=".4",marker="^",label="Censored")
    a.set(xticks=range(7),xticklabels=["0",".00625",".0125",".025",".05",".1",".2"],
          xlabel="Training noise σ",ylabel="Adam updates",ylim=(0,2790))
    a.tick_params(axis="x",labelsize=9)
    a.legend(loc="center right")
    for fit,col,label in [("fit06",NAVY,"BC"),("fit07",GREEN,"Augmented"),("fit17",RED,"BC + L2"),("fit18",AMBER,"Augmented + L2")]:
        data = pick(traces,fit=fit)
        b.plot(column(data,"step"),column(data,"S_mean"),color=col,lw=1.9,label=label)
    b.set(xlabel="Adam updates",ylabel="Network response S",xlim=(0,2600),ylim=(-.02,1.08))
    b.legend(loc="center right")
    save(fig,out,"crossings")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/spectral"))
    parser.add_argument("--out",type=Path,default=Path("figures/spectral"))
    args = parser.parse_args()
    render(args.root,args.out)
