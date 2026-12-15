"""Rebuild the Stage 0 and Stage 8 figures from recorded CSV and NPZ files."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .experiments import read_rows
from .plots import COLORS, save
from .stage0 import GAINS, HORIZONS, NOISES, RADIAL

SHIFTS=("id","rotate","reverse","random")
METHODS=("BC","Augment","Oracle")
SHAPES=("Uniform radius","Truncated Gaussian","Uniform area")


def lookup(rows, *fields):
    return {tuple(r[k] for k in fields):r for r in rows}


def line(ax,rows,metric,color,label):
    x=np.asarray([float(r["step"]) for r in rows])
    mean=np.asarray([float(r[f"{metric}_mean"]) for r in rows])
    sd=np.asarray([float(r[f"{metric}_sd"]) for r in rows])
    ax.plot(x,mean,color=color,label=label,lw=1.8)
    ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.14,linewidth=0)


def heat(fig,ax,values,xlabels,ylabels,vmin=0.,vmax=1.):
    img=ax.imshow(values,vmin=vmin,vmax=vmax,cmap="viridis",aspect="auto")
    ax.set_xticks(range(len(xlabels)),xlabels)
    ax.set_yticks(range(len(ylabels)),ylabels)
    for i,j in np.ndindex(values.shape):
        level=(values[i,j]-vmin)/(vmax-vmin)
        ax.text(j,i,f"{values[i,j]:.1%}",ha="center",va="center",fontsize=8,
                color="black" if level>.72 else "white")
    return img


def stage0(results,out):
    root=results/"stage0"
    curves=read_rows(root/"curves.csv")
    summary=lookup(read_rows(root/"summary.csv"),"family","level","horizon","bin")
    fig,ax=plt.subplots(figsize=(7.6,4.1),layout="constrained")
    for i,k in enumerate(GAINS):
        rows=[r for r in curves if r["family"]=="gain" and r["level"]==f"{k:g}"]
        ax.plot([int(r["step"]) for r in rows],[float(r["success"]) for r in rows],color=COLORS[i],
                label=f"k={k:g}",lw=2.5 if k==2.15 else 1.5)
    ax.set(xlim=(1,30),ylim=(-.02,1.04),xlabel="Navigation steps (first 30 shown)",ylabel="Cumulative success",
           title="Expert gain sweep | 10,000 paired starts per setting")
    ax.axvline(15,c=".45",lw=1,ls="--")
    ax.legend(ncol=2,loc="lower right")
    save(fig,out,"01_expert_gain")
    fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    for ax,bin_ in zip(axs,("all","far")):
        values=np.array([[float(summary["gain",f"{k:g}",str(t),bin_]["success"])
                          for t in HORIZONS] for k in GAINS])
        img=heat(fig,ax,values,HORIZONS,[f"{k:g}" for k in GAINS])
        ax.set(xlabel="Navigation horizon",ylabel="Gain k",title="All starts" if bin_=="all" else "Initial distance ≥ 0.85")
    fig.colorbar(img,ax=axs.tolist(),shrink=.74)
    fig.suptitle("Expert gain and time budget | 10,000 common starts before filtering")
    save(fig,out,"02_expert_gain_heatmap")
    fig,ax=plt.subplots(figsize=(7.6,4),layout="constrained")
    for i,sigma in enumerate(NOISES):
        fit=summary["noise",f"{sigma:g}","100","all"]["fit"]
        with np.load(root/"raw"/f"{fit}.npz") as raw:
            seen=raw["arrival"]
        frac=[((seen>0)&(seen<=t)).mean() for t in range(21)]
        ax.step(range(21),frac,where="post",label=f"sigma={sigma:g}",color=COLORS[i],lw=1.7)
    ax.set(xlabel="First arrival step",ylabel="Empirical CDF (all starts)",title="Expert noise sweep | k=2.15, 10,000 common starts")
    ax.axvline(15,c=".45",ls="--",lw=1)
    ax.legend(loc="lower right",ncol=2)
    save(fig,out,"03_expert_noise")
    fig,axs=plt.subplots(2,3,figsize=(10.2,6.2),layout="constrained")
    for i,(shape,title) in enumerate(zip(RADIAL,SHAPES)):
        fit=summary["shape",shape,"15","all"]["fit"]
        with np.load(root/"scenarios"/f"{fit}.npz") as raw:
            delta=raw["start"]-raw["goal"]
        axs[0,i].scatter(*delta[:1400].T,s=4,alpha=.25,c=COLORS[i],linewidths=0)
        axs[0,i].set(xlabel="Initial offset x",ylabel="Initial offset y",title=title,aspect="equal")
        axs[1,i].hist(np.linalg.norm(delta,axis=1),bins=np.linspace(.26,1.12,21),density=True,
                      color=COLORS[i],alpha=.9)
        axs[1,i].set(xlabel="Initial distance",ylabel="Density",ylim=(0,2.2))
    fig.suptitle("Common distance bounds | histograms: 10,000 starts, scatter: first 1,400")
    save(fig,out,"04_initial_distributions")


def frozen(results,out):
    root=results/"stage8_frozen"
    rows=read_rows(root/"curves_summary.csv")
    for metric,name in (("success","05_frozen_success"),("distance","06_frozen_distance")):
        fig,axs=plt.subplots(2,4,figsize=(13,5.6),layout="constrained",sharex=True)
        for i,mode in enumerate(("center","sample")):
            for j,shift in enumerate(SHIFTS):
                ax=axs[i,j]
                for k,method in enumerate(METHODS):
                    selected=[r for r in rows if (r["method"],r["mode"],r["shift"])==(method,mode,shift)]
                    line(ax,selected,metric,COLORS[k],method)
                ax.axvline(15,color=".45",lw=1,ls="--")
                ax.set(title=f"{mode.title()} / {shift}",xlabel="Navigation step" if i else "")
                if metric=="success":
                    ax.set_ylim(-.05,1.06)
                if not j:
                    ax.set_ylabel("Cumulative success" if metric=="success" else "Mean remaining distance")
        axs[0,0].legend(loc="best",fontsize=8)
        fig.suptitle("Frozen 650-update policies | 5 seeds × 320 starts, mean ± seed SD")
        save(fig,out,name)
    fig,axs=plt.subplots(2,2,figsize=(8.5,7),layout="constrained")
    with np.load(root/"trajectories/17_BC_center.npz") as raw:
        j=int(np.argsort(np.linalg.norm(raw["start"]-raw["goal"],axis=1),kind="stable")[239])
        goal=raw["goal"][j]
        for i,ax in enumerate(axs.flat):
            pos=raw["positions"][:,i,j]
            ax.plot(*pos.T,c=COLORS[i],lw=1.6)
            ax.scatter(*pos[[0,15,100]].T,marker="o",s=[58,26,40],color=COLORS[i])
            ax.scatter(*goal,marker="*",s=125,color="black")
            ax.annotate("0",pos[0],xytext=(4,-9),textcoords="offset points")
            ax.annotate("15",pos[15],xytext=(4,-14),textcoords="offset points")
            ax.annotate("100",pos[-1],xytext=(4,4),textcoords="offset points")
            ax.set(title=SHIFTS[i],xlabel="Position x",ylabel="Position y",aspect="equal")
    fig.suptitle(f"Frozen BC center | seed 17, start {j}, rank 240/320 by initial distance")
    save(fig,out,"07_frozen_paths")


def retrained(results,out):
    root=results/"stage8_train"
    rows=read_rows(root/"evaluations_summary.csv")
    t=str(float(json.loads((root/"configuration.json").read_text())["calibrated_horizon"]))
    data=[r for r in rows if r["horizon"]==t]
    for family,regimes,labels,name in (
        ("expert",("k1_5","base","k3","s0_05","s0_2"),
         ("k=1.5","Base","k=3","sigma=.05","sigma=.20"),"08_expert_sensitivity"),
        ("shape",("base","gaussian","area"),SHAPES,"09_matched_start_distributions")):
        fig,axs=plt.subplots(1,4,figsize=(13,4),layout="constrained",sharey=True)
        for ax,shift in zip(axs,SHIFTS):
            for i,method in enumerate(METHODS):
                selected=[next(r for r in data if r["family"]==family and r["regime"]==env
                               and r["method"]==method and r["shift"]==shift
                               and r["train_shape"]==r["test_shape"]) for env in regimes]
                x=np.arange(len(regimes))+(i-1)*.2
                ax.bar(x,[float(r["success_mean"]) for r in selected],width=.19,color=COLORS[i],
                       yerr=[float(r["success_sd"]) for r in selected],capsize=2,label=method)
            ax.set_xticks(range(len(regimes)),labels,rotation=28,ha="right")
            ax.set(title=shift,ylabel="Success" if shift=="id" else "",ylim=(0,1.14))
        axs[0].legend(loc="lower left",fontsize=8)
        fig.suptitle(f"650 updates | T test={float(t):g} | mean ± seed SD, 5 seeds × 320 starts")
        save(fig,out,name)
    fig,axs=plt.subplots(2,2,figsize=(11,6.9),layout="constrained",sharex="row",sharey="row")
    paths=read_rows(root/"process_paths_summary.csv")
    for j,(env,title) in enumerate((("base","Expert k=2.15"),("k3","Expert k=3"))):
        ax=axs[0,j]
        primary=lookup([r for r in data if r["family"]=="mechanism_grid" and r["regime"]==env],
                       "method","shift")
        for i,(reg,style) in enumerate((("0_ordinary","-"),("0.015_ordinary","--"),("0.015_compensated",":"))):
            for shift,marker in (("rotate","o"),("reverse","s")):
                pairs=[(c,primary.get((f"c{c:g}_l{reg}",shift))) for c in (.15,.5,1.)]
                pairs=[(c,r) for c,r in pairs if r]
                ax.errorbar([c for c,r in pairs],[float(r["success_mean"]) for c,r in pairs],
                            yerr=[float(r["success_sd"]) for c,r in pairs],marker=marker,ls=style,
                            color=COLORS[i],capsize=2,label=f"{reg.replace('_',' ')} {shift}")
        ax.set(title=title,xlabel="True feature scale c",ylabel="Success at 650 updates",ylim=(-.08,1.10))
        for i,method in enumerate(("normal","low","matched")):
            selected=[r for r in paths if r["regime"]==env and r["method"]==method and r["shift"]=="rotate"]
            line(axs[1,j],selected,"success",COLORS[i],method)
        axs[1,j].set(xlabel="Parameter updates",ylabel="Rotation success at T=15",ylim=(-.08,1.10))
    axs[0,0].legend(fontsize=6.4,loc="center right")
    axs[1,0].legend(fontsize=8,loc="lower right")
    fig.suptitle("Mechanism controls | 5 seeds × 320 paired starts, mean ± seed SD")
    save(fig,out,"10_mechanisms")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=Path("results"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--early-only",action="store_true",help="Plot completed calibration and frozen tests only.")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    stage0(args.results,args.out)
    frozen(args.results,args.out)
    if not args.early_only:
        retrained(args.results,args.out)


if __name__=="__main__":
    main()

