"""Ten paired figures from Stage 10 records. Bands use seed SD, never state SE."""
import argparse
from pathlib import Path
import numpy as np
from .spectral_plots import axes,save,numeric,pick,column,plt,NAVY,GREEN,AMBER,RED
from .design import SEEDS

COLORS=(NAVY,GREEN,AMBER,RED,"#6f51a5","#656b70")
TREAT=(("fit06","BC",NAVY),("fit07","50% replaced",GREEN),("fit14","c = 0.5",AMBER))


def band(ax,rows,x,y,color,label,log=False,marker=None):
    r=sorted(rows,key=lambda v:v[x])
    t=column(r,x)
    z=column(r,y+"_mean")
    sd=column(r,y+"_sd")
    low=z-sd
    if log:
        low=np.where(low>0,low,np.nan)
    ax.plot(t,z,color=color,lw=1.8,marker=marker,ms=4,label=label)
    ax.fill_between(t,low,z+sd,color=color,alpha=.14)


def render(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":11.8,"legend.frameon":False,"legend.fontsize":8.7,
                         "svg.hashsalt":"stage10"})
    def data(name):
        return numeric(root/"stats"/(name+".csv"))
    def end(fig,name,note):
        fig.supxlabel(note,fontsize=8.6,color="#405b6b")
        save(fig,out,name)
    def history(ax,group,y,title,log=False):
        for fit,label,col in group:
            band(ax,pick(traces,fit=fit),"step",y,col,label,log)
        ax.set(xlabel="Optimizer updates",ylabel=title,xlim=(0,2600))
        if log:
            ax.set_yscale("log")
        ax.legend()
    traces=data("trained_summary")
    raw_traces=data("trained")
    dirs=data("directions_summary")
    fixed=data("fixed_summary")
    fig,a,b=axes("A   First-layer exchange","B   Same weights, different marker")
    for sig,col in zip(("clean","small","large","reverse"),COLORS):
        r=pick(dirs,kind="exchange",condition=sig,step=650)
        band(a,r,"tau","du",col,{"clean":"m = x","small":"σ = 0.025","large":"σ = 0.1","reverse":"m = −x"}[sig])
    a.set(xlabel="Signed exchange step τ",ylabel="Mean preactivation change",yscale="symlog",ylim=(-.00002,.35))
    a.set_yscale("symlog",linthresh=1e-4)
    a.legend()
    for n,(k,label) in enumerate([("exchange","Exchange"),("behavior","S gradient"),("common","Common"),("random","Random")]):
        rr=[pick(dirs,kind=k,condition=s,step=650,tau=1)[0] for s in ("clean","small","reverse")]
        b.bar(np.arange(3)+.2*(n-1.5),column(rr,"action_move_mean"),.185,color=COLORS[n],
              yerr=column(rr,"action_move_sd"),capsize=2,label=label)
    b.set(xticks=[0,1,2],xticklabels=["m = x","σ = 0.025","m = −x"],ylabel="Mean center-action change")
    b.legend(loc="upper left",ncol=2)
    end(fig,"01_exchange","Frozen BC at 650 · c = 0.15 · n = 5 seeds × 256 states · mean ± SD · B: τ = +1")
    fig,a,b=axes("A   Random exchange directions","B   Direction of increasing S")
    for ax,k in ((a,"exchange"),(b,"behavior")):
        for s,l,col in zip(("clean","small","large","replace"),("m = x","σ = 0.025","σ = 0.1","Independent"),COLORS):
            band(ax,pick(dirs,kind=k,condition=s,step=650),"tau","dnll",col,l,marker="o")
        ax.set(xlabel="Signed step τ",ylabel="Change in mean NLL")
        ax.set_yscale("symlog",linthresh=1e-4)
        ax.legend(ncol=2,loc="lower center")
    end(fig,"02_nll","Frozen BC at 650 · c = 0.15 · mean ± SD across 5 seeds · 256 states each · symmetric log axis")
    fig,a,b=axes("A   Exchange vs. common response","B   Curvature along the S gradient")
    for p,style in [(0,"BC"),(.5,"50%")]:
        r=[z for z in pick(fixed,c=.15,step=650,p=p) if z["sigma"]]
        for j,k in enumerate(("ex_mean","co_mean")):
            band(a,r,"sigma",k,COLORS[j+int(p*4)],style+(" exchange" if j==0 else " common"),True,"o")
        band(b,r,"sigma","kappa",COLORS[int(2*p)],style,True,"o")
    for ax in (a,b):
        ax.set(xscale="log",yscale="log",xlabel="Diagnostic noise σ",ylabel="Model Fisher curvature")
        ax.legend()
    end(fig,"03_blocks","Fixed weights A · c = 0.15 · step 650 · 5 seeds × 256 states · mean ± SD · positive noise only")
    fig,a,b=axes("A   Exchange spectrum","B   Common-response spectrum")
    spectra=[]
    for seed in SEEDS:
        folder=root/"diagnostics"/str(seed)
        tab=numeric(folder/"fixed.csv")
        arr=np.load(folder/"spectra.npz")["fixed"]
        spectra.append({(r["sigma"],r["p"]):arr[i] for i,r in enumerate(tab) if r["step"]==650 and r["c"]==.15})
    for j,ax in enumerate((a,b)):
        for (s,p),col in zip(((.00625,0),(.025,0),(.1,0),(.025,.5)),COLORS):
            v=np.stack([z[s,p][j,::-1] for z in spectra])
            t=np.arange(1,97)
            ax.plot(t,v.mean(0),lw=1.7,color=col,label=f"σ={s:g}, p={p:g}")
            ax.fill_between(t,v.min(0),v.max(0),color=col,alpha=.13)
        ax.set(yscale="log",xlabel="Eigenvalue index (descending)",ylabel="Eigenvalue")
        ax.legend()
    end(fig,"04_spectrum","Fixed weights A · c = 0.15 · step 650 · mean and min–max across 5 seeds · 96 eigenvalues per block")
    fig,a,b=axes("A   Exchange block","B   Common-response block")
    history(a,TREAT,"ex_mean","Trace / 96",True)
    history(b,TREAT,"co_mean","Trace / 96",True)
    end(fig,"05_training","Trained models B · σ = 0.025 · no L2 · mean ± SD across 5 seeds · lower band omitted where nonpositive")
    fig,a,b=axes("A   Marker response","B   Behavior-direction curvature")
    history(a,TREAT,"S","Normalized marker response S")
    a.axhline(.1,color=".3",ls=":",lw=1)
    history(b,TREAT,"kappa","Rayleigh quotient κ",True)
    end(fig,"06_behavior","Trained models B · σ = 0.025 · mean ± SD across 5 seeds · S uses 512 states, κ uses 256 separate states")
    fig,pair=plt.subplots(1,3,figsize=(10.5,3.8),layout="constrained")
    windows=data("windows_summary")
    for j,(ax,k,label) in enumerate(zip(pair,("kappa","grad_ex","update_ex"),("A   Effective curvature","B   Exchange gradient","C   Actual Adam step"))):
        for i,(fit,short,col) in enumerate(TREAT[:2]):
            rr=pick(windows,fit=fit) if j else [r for r in pick(traces,fit=fit) if r["step"] in (100,650,2600)]
            xx=np.arange(3)+.19*(2*i-1)
            y=column(rr,k+"_mean")
            ax.bar(xx,y,.35,color=col,label=short)
            if j:
                ax.errorbar(xx,y,yerr=column(rr,k+"_sd"),fmt="none",ecolor=".25",capsize=2)
            else:
                for si,seed in enumerate(SEEDS):
                    ys=[v["kappa"] for v in pick(raw_traces,seed=seed,fit=fit) if v["step"] in (100,650,2600)]
                    ax.scatter(xx+.052*(si-2),ys,color="#272c34",s=7,zorder=4)
        ax.set_title(label,loc="left",color="#203d4b",fontweight="bold")
        ax.set(xticks=[0,1,2],xticklabels=["100","650","2600"],xlabel="Window end (updates)")
        if j==0:
            ax.set_yscale("log")
            ax.set_ylim(3e-4,20)
        if j==1:
            ax.legend(loc="upper left")
    end(fig,"07_augmentation","c = 0.15 · σ = 0.025 · 5 seeds · A: endpoint mean and seed dots · B/C: window mean norm ± SD, starts 0 / 100 / 650")
    fig,a,b=axes("A   Early curvature and first crossing","B   Leave-one-seed-out error")
    pred=data("prediction")
    for p,col,label in ((0,NAVY,"No replacement"),(.5,GREEN,"50% replaced")):
        rr=pick(pred,p=p,status="crossed")
        a.scatter(column(rr,"kappa"),column(rr,"first"),s=21,alpha=.7,color=col,label=label)
    rr=[r for r in pred if r["kappa"] and r["status"]=="censored"]
    a.scatter(column(rr,"kappa"),[2600]*len(rr),marker="^",color=RED,label="Censored")
    a.set(xscale="log",xlabel="κ at update 100",ylabel="First crossing (updates)",ylim=(0,2800))
    a.legend(loc="upper right")
    folds=pick(data("folds"),subset="all")
    for i,(k,l,col) in enumerate((("error","A / κ",RED),("baseline","Constant",NAVY))):
        b.bar(np.arange(5)+.19*(2*i-1),column(folds,k),.36,color=col,label=l)
    b.set(xticks=np.arange(5),xticklabels=SEEDS,xlabel="Held-out seed",ylabel="Mean absolute log error")
    b.legend()
    end(fig,"08_prediction","No L2 · 70 crossings, 10 positive-κ censored, 5 zero-κ omitted · each bar uses 14 observed crossings")
    fig,a,b=axes("A   Approximation error by direction","B   Exchange error by checkpoint")
    for ax in (a,b):
        series=([("exchange",650,"Exchange"),("common",650,"Common"),("random",650,"Random"),("behavior",650,"S gradient")]
                if ax==a else [("exchange",t,f"Step {t}") for t in (0,20,100,650,2600)])
        for (k,t,l),col in zip(series,COLORS):
            rr=[r for r in pick(dirs,kind=k,step=t,condition="reverse") if r["tau"]>0]
            band(ax,rr,"tau","taylor_rms",col,l,True,"o")
        ax.set(xscale="log",yscale="log",xlabel="Positive perturbation τ",ylabel="Latent-mean Taylor RMSE")
        ax.legend()
    end(fig,"09_taylor","Reversed marker · c = 0.15 · A at step 650 · 5 seeds × 256 states · mean ± SD · all signed steps in CSV")
    fig,a,b=axes("A   Shortcut response","B   Reversal success")
    ctr=data("controls_summary")
    for i,(method,label) in enumerate(zip(("linear_GD","mlp_GD","mlp_Adam","fixed_Adam","learned_Adam","mini"),
            ("Linear GD","MLP GD","MSE Adam","Fixed NLL","Learned NLL","Mini-batch NLL"))):
        rr=pick(ctr,method=method) if i<5 else pick(traces,fit="fit06")
        for ax,k in ((a,"S"),(b,"reverse")):
            band(ax,rr,"step",k,COLORS[i],label)
            if i==3: ax.lines[-1].set_linestyle("--")
    a.legend(ncol=2,loc="center right",fontsize=8)
    a.set(xlabel="Updates",ylabel="Marker response S")
    b.set(xlabel="Updates",ylabel="Success fraction",ylim=(-.05,1.1))
    end(fig,"10_controls","c = 0.15 · σ = 0.025 · mean ± SD over 5 seeds · full log except mini-batch · matching curves overlap")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    render(args.root,args.out)
