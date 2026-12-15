"""Plot archived means with individual training-seed variation."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .experiments import read_rows

COL=dict(G_normal='#477493',G_low='#153c68',G_uniform='#008e84',F_normal='#7961aa',
         F_low='#b63930',F_uniform='#078470',F_early='#dd8722',F_late='#3467b0')
LABEL=dict(G_normal='Gaussian · 1',G_low='Gaussian · 0.15',G_uniform='Gaussian · uniform',
           F_normal='Flow · 1',F_low='Flow · 0.15',F_uniform='Flow · uniform',
           F_early='Early only',F_late='Late only')
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
       'axes.edgecolor':'#789399','axes.labelcolor':'#243d50','text.color':'#213d4d',
       'axes.titleweight':'bold','svg.fonttype':'none','svg.hashsalt':'s12'})


def run(root,out):
    out.mkdir(parents=True)
    def table(name):
        return read_rows(root/'stats'/(name+'_summary.csv'))
    def panels():
        fig,axs=plt.subplots(1,2,figsize=(10,3.65))
        for ax in axs:
            ax.grid(axis='y',color='#dce7eb',lw=.7)
            ax.set_axisbelow(True)
        return fig,axs
    def save(fig,key):
        fig.tight_layout(pad=1.1)
        for ext in ['png','svg']:
            fig.savefig(out/(key+'.'+ext),dpi=200,metadata={'Date':None} if ext=='svg' else None)
        plt.close(fig)
    def series(ax,rows,x,y,arm,label=None,factor=1,dash=None,marker=None,color=None,shade=True):
        vals=sorted([r for r in rows if r['arm']==arm],key=lambda r:float(r[x]))
        xx=np.array([float(r[x]) for r in vals])
        yy=np.array([float(r[y+'_mean']) for r in vals])*factor
        sd=np.array([float(r[y+'_sd']) for r in vals])*factor
        tone=color or COL[arm]
        if shade:
            ax.fill_between(xx,yy-sd,yy+sd,color=tone,alpha=.10,lw=0)
        ax.plot(xx,yy,color=tone,label=label or LABEL[arm],lw=2,
                ls=dash or ('--' if arm.startswith('G') else '-'),marker=marker,ms=4)
    def title(ax,name,x,y):
        ax.set(title=name,xlabel=x,ylabel=y)
    trace,checks,local,times=map(table,['trace','checks','local','times'])
    fig,(a,b)=panels()
    for name in ('G_low','F_low','G_normal','F_normal','G_uniform','F_uniform'):
        series(a,trace,'step','S',name)
        series(b,checks,'step','reverse',name,marker='o',factor=100,shade=False)
    a.axhline(.1,color='#607681',lw=.8,ls=':')
    title(a,'A    Response to a marker flip','Training updates','Latent response S')
    title(b,'B    Sampled navigation','Training updates','Reversal success (%)')
    a.legend(frameon=False,fontsize=8,loc='upper right',ncol=2)
    save(fig,'01_transfer')
    fig,(a,b)=panels()
    for ax,step in zip((a,b),(650,2600)):
        subset=[r for r in times if int(r['step'])==step]
        for arm in ('F_low','F_uniform'):
            for key,tag,ls in [('field_id','ID','-'),('field_reverse','reversal','--')]:
                series(ax,subset,'tau',key,arm,('Plain' if arm=='F_low' else 'Uniform')+' / '+tag,dash=ls,marker='o')
        title(ax,('A' if step==650 else 'B')+f'    {step} updates','Generation time','Velocity RMSE (log scale)')
        ax.set_yscale('log')
        ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper left')
        ax.set_ylim(.05,16)
    save(fig,'02_field')
    fig,(a,b)=panels()
    subset=[r for r in local if r['point']=='both']
    for k,title_,tone in [('full_rms','Full derivative','#13796a'),('direct_rms','Direct integral','#ac4136')]:
        series(a,subset,'step',k,'F_low',title_,marker='o',color=tone)
    title(a,'A    Low scale, no replacement','Training updates','Marker Jacobian RMS')
    subset=[r for r in table('finite') if r['step']=='2600']
    for k,title_,tone in [('full_rel','Full / latent','#13796a'),('direct_rel','Direct / latent','#ac4136'),
                          ('action_full','Full / bounded','#13796a'),('action_direct','Direct / bounded','#ac4136')]:
        series(b,subset,'fraction',k,'F_low',title_,marker='o',color=tone,dash='--' if 'action' in k else '-')
    title(b,'B    Linearization at 2600 updates','Fraction of full reversal','Relative error (log scale)')
    b.set_yscale('log')
    a.legend(frameon=False);b.legend(frameon=False,fontsize=8,loc='lower right')
    save(fig,'03_feedback')
    fig,(a,b)=panels()
    for step,color in [(650,'#bc5b1c'),(2600,'#176791')]:
        subset=[r for r in times if int(r['step'])==step]
        series(a,subset,'tau','term_rms','F_low',str(step)+' updates',marker='o',color=color)
    title(a,'A    Marker contribution by interval','Generation time (bin midpoint)','Terminal Jacobian RMS')
    a.legend(frameon=False)
    sub=table('channels')
    for k,title_,tone in [('x_early','True displacement','#13796a'),('m_early','Marker','#ac4136')]:
        series(b,sub,'step',k,'F_low',title_,marker='o',color=tone,factor=100)
    b.axhline(100*.1/np.sqrt(1.01),color='#677289',ls=':',label='Ideal location shift')
    b.set_ylim(0,20)
    title(b,'B    Do late contributions imply a shortcut?','Training updates','Early share (%)')
    b.legend(frameon=False,fontsize=8)
    save(fig,'04_timing')
    if any(r['arm']=='F_late' for r in trace):
        fig,(a,b)=panels()
        for k in ('F_uniform','F_early','F_late'):
            series(a,trace,'step','S',k)
        a.axhline(.1,color='#697b84',ls=':')
        a.set_ylim(0,.33)
        title(a,'A    Equal replacement budget','Training updates','Latent response S')
        a.legend(frameon=False,fontsize=8)
        rows=read_rows(root/'stats/checks_paired.csv')
        for i,t in enumerate([100,300,650,1300,2600]):
            sub=[float(r['S']) for r in rows if r['left']=='F_late' and r['right']=='F_uniform' and int(r['step'])==t]
            b.scatter(i+np.linspace(-.12,.12,len(sub)),sub,s=21,color='#3467b0',alpha=.8)
            b.plot([i-.2,i+.2],[np.mean(sub)]*2,lw=2.5,color='#102f43')
        b.axhline(0,color='#798d97',lw=.9)
        b.set_xticks(range(5),['100','300','650','1300','2600'])
        title(b,'B    Late only minus uniform','Checkpoint (updates)','Paired difference in S')
        save(fig,'05_schedule')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    run(args.root,args.out)

