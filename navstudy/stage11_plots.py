"""Figures from the archived Stage 11 CSVs, with seed-level dispersion."""
from pathlib import Path
import argparse
import numpy as np
from .spectral_plots import axes,save,numeric,pick,column,plt,NAVY,GREEN,AMBER,RED
from .design import SEEDS
from .stage11_train import METHODS

ORDER=("drop","half","adam","boost","double")
COLORS=(RED,"#ae7411",NAVY,"#8052a2",GREEN)


def render(root,out):
    out.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
        "axes.titlesize":11.6,"legend.frameon":False,"legend.fontsize":8.4,"svg.hashsalt":"stage11"})
    traces=numeric(root/"stats/traces_summary.csv")
    events=numeric(root/"stats/events.csv")
    allocation=numeric(root/"theory/allocation.csv")
    fig,a,b=axes("A   Linear model  /  signed marker share","B   Collinear MLP  /  final dependence")
    for c,col in zip((.15,.5,1.,2.),(GREEN,NAVY,AMBER,RED)):
        d=pick(allocation,c=c,method="adam")
        a.plot(column(d,"alpha"),column(d,"theory"),lw=1.8,color=col,label=f"c = {c:g}")
        a.scatter(column(d,"alpha"),column(d,"marker"),color=col,s=25,edgecolor="white",zorder=3)
    a.set(xlabel="Exchange multiplier",ylabel="Marker coefficient / expert gain")
    a.legend(ncol=2)
    rr=numeric(root/"stats/rebuild.csv")
    for i,s in enumerate(SEEDS):
        rows=sorted(pick(rr,step=2600,seed=s),key=lambda v:v["alpha"])
        b.plot(column(rows,"alpha"),column(rows,"online_S"),"o-",ms=3,lw=1.5,label=f"Seed {s}")
    b.set(xlabel="Exchange multiplier",ylabel="S   (expanded vertical scale)")
    b.legend(ncol=2)
    save(fig,out,"01_collinear")
    def band(ax,m,y,col,label):
        rows=pick(traces,method=m,sigma=.025)
        t=column(rows,"step")
        avg=column(rows,y+"_mean")
        sd=column(rows,y+"_sd")
        ax.plot(t,avg,color=col,lw=2,label=label)
        ax.fill_between(t,np.maximum(0,avg-sd),np.minimum(1,avg+sd) if y!="S" else avg+sd,color=col,alpha=.10)
    fig,a,b=axes("A   Dependence on the marker","B   Reversed-marker success")
    for ax,y in ((a,"S"),(b,"reverse")):
        for m,col in zip(ORDER,COLORS):
            band(ax,m,y,col,f"α = {METHODS[m]:g}")
        ax.set(xlim=(0,2600),ylim=(-.025,1.09),xlabel="Training updates",ylabel=y if y=="S" else "Success rate")
    a.axhline(.1,color="#566977",ls=":",lw=1)
    a.legend(ncol=2,loc="upper right")
    save(fig,out,"02_dynamics")
    fig,a,b=axes("A   Signed first-order contributions","B   Exchange effect after one update")
    windows=numeric(root/"stats/windows_summary.csv")
    positions=np.arange(3)
    for j,(key,col,label) in enumerate([("I_E",GREEN,"Exchange"),("I_C",NAVY,"Common"),("I_R",AMBER,"Other")]):
        rows=pick(windows,sigma=.025,method="adam")
        a.bar(positions+.23*(j-1),column(rows,key+"_mean")*1000,.22,color=col,label=label,
              yerr=column(rows,key+"_sd")*1000,capsize=2)
    a.set(xticks=positions,xticklabels=["0–99","100–649","650–2599"],ylabel="Change in S²  × 1000",xlabel="Sampled update window")
    a.axhline(0,color="#43545e",lw=.8)
    a.legend()
    ef=numeric(root/"stats/effects.csv")
    for m,col,lbl in (("adam",NAVY,"Adam"),("aug",GREEN,"50% replaced")):
        d=pick(ef,method=m,sigma=.025)
        b.scatter(column(d,"I_E")*1000,column(d,"delete_E")*1000,color=col,s=10,alpha=.48,label=lbl)
    lim=b.get_xlim()
    b.plot(lim,lim,":",color="#516370")
    b.set(xlabel="Linear approximation  × 1000",ylabel="Deletion contrast  × 1000")
    b.legend()
    save(fig,out,"03_attribution")
    fig,a,b=axes("A   First post-peak S ≤ 0.1","B   Both shifts reach 95%")
    for ax,k in ((a,"first"),(b,"ood")):
        for i,m in enumerate(("sgd",*ORDER,"aug","aug2")):
            vals=[r[k] for r in pick(events,sigma=.025,method=m) if r[k]!=""]
            if vals:
                ax.scatter(vals,np.full(len(vals),i)+np.linspace(-.12,.12,len(vals)),color=GREEN,s=16)
                ax.plot(np.mean(vals),i,"|",ms=13,mew=2,color=NAVY)
            if len(vals)<5:
                ax.text(2600,i,f"{5-len(vals)} NR",va="center",ha="right",color=RED,fontsize=9)
        ax.set(yticks=np.arange(8),yticklabels=["SGD","α = 0","α = 0.5","Adam","α = 1.5","α = 2","Aug.","Aug. + 2"],
               xlabel="Training updates",xlim=(-30,2700),ylim=(7.6,-.6))
    fig.supxlabel("Dots: observed seeds     |     Line: mean of observed times     |     NR: not reached by 2600",fontsize=9)
    save(fig,out,"04_times")
    fig,a,b=axes("A   Direction and length at default noise","B   Changing the training noise")
    nm=numeric(root/"norm/results.csv")
    for s in SEEDS:
        v=[pick(nm,seed=s,method=m)[0]["first"] for m in ("adam","angle","length","double")]
        a.plot(range(4),v,marker="o",lw=1.4,ms=4,label=str(s))
    a.set(xticks=range(4),xticklabels=["Adam","Direction","Length","Both"],ylabel="First post-peak S ≤ 0.1  (updates)")
    a.legend(ncol=3)
    for m,col in zip(ORDER,COLORS):
        d=pick(traces,method=m,step=2600)
        b.plot(range(4),column(d,"S_mean"),"o-",ms=4,lw=1.7,color=col,label=f"α = {METHODS[m]:g}")
    b.set(xticks=range(4),xticklabels=["0","0.0125","0.025","0.05"],xlabel="Training marker noise",ylabel="Final S")
    b.legend()
    save(fig,out,"05_controls")
    fig,a,b=axes("A   Normal-marker success","B   Reversed-marker success")
    for ax,y in ((a,"id"),(b,"reverse")):
        for m,col,lbl in (("adam",NAVY,"Adam"),("double",AMBER,"α = 2"),("aug",GREEN,"Aug."),("aug2",RED,"Aug. + 2")):
            band(ax,m,y,col,lbl)
        ax.set(xlim=(0,350),ylim=(-.03,1.07),xlabel="Training updates",ylabel="Success rate")
    b.legend(loc="center right")
    save(fig,out,"06_augmentation")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    render(args.root,args.out)
