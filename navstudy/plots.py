"""Draw the seven-stage figures from the generated stage tables."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .experiments import read_rows


COLORS=("#37699c","#cb7831","#268372","#ad5155","#78618b","#50737e",
        "#2b505d","#a35976","#8d702d","#5277a3","#537c4c")


def table(root, stage, name):
    return read_rows(root/"stages"/stage/(name+"_summary.csv"))


def index(rows, *fields):
    return {tuple(r[k] for k in fields):r for r in rows}


def save(fig,out,name):
    for suffix in ("png","svg"):
        fig.savefig(out/f"{name}.{suffix}",dpi=170,bbox_inches="tight")
    plt.close(fig)


def style(axis, xlabel, ylabel):
    axis.set(xlabel=xlabel,ylabel=ylabel)
    axis.grid(alpha=.2)
    axis.spines[["top","right"]].set_visible(False)


def lines(axis, data, methods, value, *, x="step", shift=None, percent=False, bands=False):
    factor=100 if percent else 1
    for i, (name, label) in enumerate(methods):
        rows=[r for r in data if r["method"]==name and (shift is None or r["shift"]==shift)]
        rows.sort(key=lambda r:float(r[x]))
        if not rows:
            continue
        xx=[float(r[x]) for r in rows]
        yy=np.array([factor*float(r[value+"_mean"]) for r in rows])
        axis.plot(xx,yy,label=label,color=COLORS[i%len(COLORS)],lw=1.6,ls=("--" if i>=6 else "-"))
        if bands and i in (0,1,4):
            sd=np.array([factor*float(r[value+"_sd"] or 0) for r in rows])
            lo,hi=yy-sd,yy+sd
            if percent:
                lo,hi=np.clip(lo,0,100),np.clip(hi,0,100)
            axis.fill_between(xx,lo,hi,color=COLORS[i%len(COLORS)],alpha=.12,linewidth=0)
    if percent:
        axis.axhline(95,color="#697983",ls=":",lw=.8)
        axis.set_ylim(-2,103)


def heat(axis, grid, x_labels, y_labels):
    axis.imshow(grid,aspect="auto",vmin=0,vmax=100,cmap="BuGn")
    axis.set(xticks=range(len(x_labels)),xticklabels=x_labels,yticks=range(len(y_labels)),yticklabels=y_labels)
    axis.tick_params(axis="x",labelrotation=24,labelsize=8)
    for (i,j),v in np.ndenumerate(grid):
        axis.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=8,
                  color="white" if v>66 else "#172835")


def diagnostic_figures(root,out):
    rho=table(root,"stage1","rho_grid")
    cf=table(root,"stage1","diagnostics")
    lookup=index(rho,"method","step","mode","shift")
    interventions=("id","rho+0.5","random","rho-0.5","reverse")
    methods=("BC","Augment","Invariance","Gradient","Oracle")
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    for i,name in enumerate(methods):
        for mode,ls in (("center","-"),("sample",":")):
            values=[100*float(lookup[name,"650.0",mode,s]["success_mean"]) for s in interventions]
            axes[0].plot([-1,-.5,0,.5,1],values[::-1],ls=ls,color=COLORS[i],
                         label=name if mode=="center" else None,marker="o",ms=3)
    axes[0].legend(frameon=False,fontsize=8,loc="lower right")
    axes[0].set_title("Solid: center action; dotted: sampled action",fontsize=10)
    style(axes[0],"Marker association rho","Success (%)")
    diag=index(cf,"method","step","shift")
    v=[float(diag[name,"650.0","reverse"]["action_l2_mean"]) for name in methods]
    s=[float(diag[name,"650.0","reverse"]["action_l2_sd"] or 0) for name in methods]
    axes[1].bar(methods,v,yerr=s,color=COLORS[:5],capsize=3)
    axes[1].tick_params(axis="x",rotation=15)
    style(axes[1],"Training method","Action shift after reversal (L2)")
    save(fig,out,"01_diagnostics")

    row=index(table(root,"stage2","rho_grid"),"method","mode","shift")
    fig,axes=plt.subplots(1,3,figsize=(11.6,3.45),layout="constrained",sharey=True)
    for axis,c_value in zip(axes,(1.,.5,.15)):
        grid=np.array([[100*float(row[f"c{c_value:g}_l{lam:g}_n{n:g}","center","reverse"]["success_mean"])
                       for n in (.025,.05,.1)] for lam in (0.,.015)])
        heat(axis,grid,("0.025","0.05","0.10"),("L2 = 0","L2 = 0.015"))
        axis.set(title=f"Signal scale {c_value:g}",xlabel="Training marker noise")
    fig.suptitle("Reversal success (%) at 650 steps")
    save(fig,out,"02_factors")


def paths_figure(root,out,stage,name,methods):
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.65),layout="constrained")
    lines(axes[0],table(root,stage,"joint"),methods,"success",percent=True,bands=True)
    lines(axes[1],table(root,stage,"diagnostics"),methods,"action_l2",shift="reverse",bands=True)
    axes[0].legend(frameon=False,fontsize=8)
    style(axes[0],"Optimizer updates","Min. OOD success (%)")
    style(axes[1],"Optimizer updates","Reversal action difference (L2)")
    save(fig,out,name)


def budget_figure(root,out):
    rows=table(root,"stage5","joint")
    methods=[(name,name) for name in ("A","F","E","B","G")]
    fig,axes=plt.subplots(1,2,figsize=(10.2,3.65),layout="constrained")
    lines(axes[0],rows,methods,"success",percent=True)
    lines(axes[1],rows,methods,"success",x="processed_mean",percent=True)
    style(axes[0],"Optimizer updates","Min. OOD success (%)")
    style(axes[1],"Cumulative processed inputs","Min. OOD success (%)")
    axes[0].legend(frameon=False,fontsize=8,ncol=3)
    save(fig,out,"05_budget")


def scale_figure(root,out):
    rows=table(root,"stage6_grid","joint")
    checkpoints={r["method"]:r for r in rows if r["step"]=="650.0"}
    strengths=sorted(float(n.split("_")[1][1:]) for n in checkpoints if n.startswith("c1_") and n.endswith("_raw"))
    fig,axes=plt.subplots(1,2,figsize=(10.1,3.7),layout="constrained")
    for i,c in enumerate((1.,.5,.15)):
        for variant,ls in (("raw","-"),("comp","--"),("std",":")):
            if c==1 and variant=="comp":
                continue
            values=[]
            for l in strengths:
                v=variant if l or variant!="comp" else "raw"
                values.append(100*float(checkpoints[f"c{c:g}_l{l:g}_{v}"]["success_mean"]))
            axes[0].plot(strengths,values,label=f"c {c:g}, {variant}",color=COLORS[i],ls=ls,marker="o",ms=3)
    style(axes[0],"Explicit L2 coefficient","Min. OOD success at step 650 (%)")
    axes[0].legend(frameon=False,fontsize=7,ncol=2)
    rows=table(root,"stage6_process","output_agreement")
    lines(axes[1],rows,[("low","Low scale"),("matched","Matched init"),("channel","Channel LR"),
                        ("matched_channel","Matched init + channel LR")],"center_rmse",shift="reverse")
    axes[1].set_yscale("symlog",linthresh=1e-7)
    style(axes[1],"Optimizer updates","Center-action RMSE vs unit scale")
    axes[1].legend(frameon=False,fontsize=7)
    save(fig,out,"06_scale")


def unified_figures(root,out):
    methods=[("low","BC"),("standardize","Standardize"),("matched","Matched init"),
             ("channel","Channel LR"),("matched_channel","Matched init + LR"),
             ("augment","Augment"),("matched_augment","Matched init + aug."),
             ("standardize_augment","Standardize + aug."),("compensate","Comp. L2"),
             ("compensate_augment","Comp. L2 + aug."),("oracle","Oracle")]
    fig,axes=plt.subplots(2,2,figsize=(11.3,6.9),layout="constrained")
    thresholds=[]
    for stage,title,axis in zip(("stage7_no_l2","stage7_l2"),("No L2","L2 = 0.015"),axes):
        lines(axis[0],table(root,stage,"joint"),methods,"success",percent=True)
        lines(axis[1],table(root,stage,"diagnostics"),methods,"action_l2",shift="reverse")
        axis[0].set_title(title,loc="left")
        style(axis[0],"Optimizer updates","Min. OOD success (%)")
        style(axis[1],"Optimizer updates","Reversal action difference (L2)")
        thresholds.append(read_rows(root/"stages"/stage/"thresholds.csv"))
    axes[1,1].legend(frameon=False,fontsize=7,ncol=2)
    save(fig,out,"07_unified")

    fig,axes=plt.subplots(1,2,figsize=(10.7,4.3),layout="constrained",sharey=True)
    for rows,title,axis in zip(thresholds,("No L2","L2 = 0.015"),axes):
        for i,(name,label) in enumerate(methods):
            for j,row in enumerate(r for r in rows if r["method"]==name):
                reached=row["reached"]=="1"
                axis.scatter(float(row["first_step"] if reached else row["cutoff"]),i+(j-2)*.11,
                             marker="o" if reached else ">",edgecolor=COLORS[i],
                             facecolor=COLORS[i] if reached else "none",s=29)
        axis.set(xlabel="First observed joint 95% step",title=title,xlim=(-40,2730),
                 yticks=range(len(methods)),yticklabels=[label for _,label in methods])
        axis.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("One point per seed. Open arrows indicate no observed crossing.",fontsize=11)
    save(fig,out,"08_thresholds")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    diagnostic_figures(args.formal,out)
    paths_figure(args.formal,out,"stage3","03_training_path",
                 [("normal","Unit scale"),("low","Low scale"),("matched","Matched init")])
    paths_figure(args.formal,out,"stage4","04_augmentation_init",
                 [(n,n+" "+tag) for n,tag in zip("ABCD",("BC","Augment","Matched","Matched + aug."))])
    budget_figure(args.formal,out)
    scale_figure(args.formal,out)
    unified_figures(args.formal,out)


if __name__=="__main__":
    main()
