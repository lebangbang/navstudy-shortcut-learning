"""Stage 12 mathematical and archive checks, CPU only, no network or training."""
import json
import hashlib
import unittest
import numpy as np
import torch

from navstudy.design import CHECKPOINTS, SEEDS
from navstudy.experiments import read_rows
from navstudy.stage12_flow import (integrate,oracle,exact_path,endpoints,variation,K,Flow)
from navstudy.stage12_train import balanced_times,rng,model_for,decide,PLAN,ROOT
from navstudy.stage12_followup import theory
from navstudy.stage12_eval import measure,sources
from navstudy.stage10_replay import setup
from navstudy.spectral_network import PROBES
from navstudy.spectral_summary import event

ARCH=ROOT/'results/stage12'
STATS=ARCH/'stats'


class FlowChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()

    def test_oracle(self):
        x,z=torch.randn(2,50,2,generator=rng(41),dtype=torch.double)
        t=.63
        q=lambda u:exact_path(x,z,u)
        fd=(q(t+1e-6)-q(t-1e-6))/(2e-6)
        torch.testing.assert_close(fd,oracle(x,q(t),t),atol=1e-8,rtol=1e-8)
        torch.testing.assert_close(integrate(oracle,x,z,128),K*x+.1*z,atol=5e-6,rtol=1e-5)
        a=theory()
        for k in ('early','direct','full'):
            self.assertAlmostEqual(a[k],a[k+'_quad'],8)

    def test_autograd_and_midpoint(self):
        model=model_for('F_low',17).double()
        o=torch.randn(6,4,dtype=torch.double,generator=rng(9),requires_grad=True)
        z=torch.randn(6,2,dtype=torch.double,generator=rng(10))
        y=integrate(model,o,z)
        g=torch.stack([torch.autograd.grad(y[:,j].sum(),o,retain_graph=True)[0] for j in (0,1)],1)
        for true,sl in [(True,slice(0,2)),(False,slice(2,None))]:
            pred,parts,_,_=variation(model,o.detach(),z,true_channel=true)
            torch.testing.assert_close(pred,y)
            torch.testing.assert_close(parts.sum(1),g[:,:,sl],atol=1e-12,rtol=1e-10)
        self.assertTrue((y.tanh().abs()<=1).all())

    def test_identical_times_and_counts(self):
        t,early=balanced_times(rng(17))
        self.assertEqual(int(early.sum()),96)
        self.assertEqual(int(early[:96].sum()),48)
        self.assertTrue(torch.equal(early,(t[:,0]<.5)))
        self.assertTrue(torch.equal(t,balanced_times(rng(17))[0]))
        for a,schedule in [('F_low',[0,0]),('F_early',[96,0]),('F_late',[0,96]),('F_uniform',[48,48])]:
            for seed in SEEDS:
                counts=np.load(ARCH/'fits'/str(seed)/a/'counts.npy')
                self.assertEqual(counts.shape,(2600,2))
                self.assertTrue(np.all(counts==schedule))

    def test_screen(self):
        cfg=json.loads((ARCH/'config.json').read_text())
        self.assertEqual(cfg['plan_sha256'],hashlib.sha256(PLAN.read_bytes()).hexdigest())
        self.assertFalse(set(cfg['development']) & set(cfg['seeds']))
        screen=read_rows(ARCH/'screen.csv')
        decision=json.loads((ARCH/'decision.json').read_text())
        self.assertEqual([float(r[k]) for r in screen for k in ['early650','early1300']],decision['shares'])
        self.assertEqual(decide(decision['shares']),decision['dominant'])
        self.assertEqual(decide([.3,.65,.15,.2]),'neither')

    def test_shapes_losses_and_gaussian(self):
        runs=read_rows(ARCH/'runs.csv')
        self.assertEqual(len(runs),40)
        self.assertEqual(sum(int(r['replayed']) for r in runs),10)
        for row in runs:
            f=ARCH/'fits'/row['seed']/row['arm']
            loss=np.load(f/'loss.npy')
            self.assertTrue(len(loss)==2600 and np.isfinite(loss).all())
            self.assertEqual(sorted(torch.load(f/'states.pt',weights_only=True)),PROBES)
        x,z=sources(17,128,8,False)
        m=model_for('G_low',17)
        mu=m(endpoints(x,x)[0])[0].chunk(2)
        ref=(mu[0]-mu[1]).norm()/(2*K*x.norm())
        self.assertAlmostEqual(measure(m,x,z)['S'],float(ref.detach()),6)

    def test_all_sampling_records(self):
        table=read_rows(STATS/'checks.csv')
        self.assertEqual(len(table),240)
        for r in read_rows(ARCH/'runs.csv'):
            s,a=r['seed'],r['arm']
            with np.load(ARCH/'eval'/s/a/'raw.npz') as pack,np.load(ARCH/'eval'/f'input{s}.npz') as source:
                latent=pack['latent']
                hit=pack['arrivals']
                self.assertTrue(np.isfinite(latent).all() and hit.min()>=0 and hit.max()<=15)
                self.assertEqual(latent.shape,(6,32,2,256,2))
                mu=latent.mean(1)
                for j,t in enumerate(CHECKPOINTS):
                    q=next(x for x in table if x['seed']==s and x['arm']==a and int(x['step'])==t)
                    for val,k in zip((hit[j]>0).mean(1),['id','rotate','reverse']):
                        self.assertAlmostEqual(val,float(q[k]),12)
                    self.assertAlmostEqual(np.linalg.norm(mu[j,0]-mu[j,1])/(2*K*np.linalg.norm(source['x'])),float(q['S']),5)

    def test_events_and_derivatives(self):
        trace=read_rows(STATS/'trace.csv')
        self.assertEqual(len(trace),40*63)
        for row in read_rows(STATS/'events.csv'):
            sub=[dict(step=int(r['step']),S=float(r['S'])) for r in trace
                 if r['seed']==row['seed'] and r['arm']==row['arm']]
            self.assertEqual([r['step'] for r in sub],PROBES)
            calc=event(sub)
            for k in ('first','sustained','status'):
                self.assertEqual(str(calc[k]),row[k])
        loc=read_rows(STATS/'local.csv')
        self.assertEqual(len(loc),450)
        self.assertLess(max(float(r['fd_max']) for r in loc),1e-6)
        for seed in SEEDS:
            with np.load(ARCH/'diag'/str(seed)/'F_low'/'propagation.npz') as raw:
                for t in CHECKPOINTS:
                    np.testing.assert_allclose(raw[f'Jparts{t}'].sum(1),raw[f'fd{t}'],atol=1e-7)

    def test_paired_summary(self):
        obs=read_rows(STATS/'checks.csv')
        for row in read_rows(STATS/'checks_contrasts.csv'):
            def scores(arm):
                return {r['seed']:float(r['S']) for r in obs if r['arm']==arm and r['step']==row['step']}
            a,b=scores(row['left']),scores(row['right'])
            delta=[a[str(seed)]-b[str(seed)] for seed in SEEDS]
            self.assertAlmostEqual(float(row['S_mean']),np.mean(delta),10)
            self.assertAlmostEqual(float(row['S_sd']),np.std(delta,ddof=1),10)



    def test_saved_channel_shares_against_autograd(self):
        # Split the actual observation into two independent leaves. This
        # checks the partition and both input channels without using partials().
        for rec in read_rows(STATS/'channels.csv'):
            seed,arm,t=int(rec['seed']),rec['arm'],int(rec['step'])
            with np.load(ARCH/'diag'/f'input{seed}.npz') as raw:
                o,z=endpoints(torch.from_numpy(raw['x']),torch.from_numpy(raw['z']))
            m=model_for(arm,seed).double().requires_grad_(False)
            m.load_state_dict(torch.load(ARCH/'fits'/str(seed)/arm/'states.pt',weights_only=True)[t])
            a,b=o.clone().requires_grad_(),o.clone().requires_grad_()
            def field(_,u,tau):
                return m(a if tau<.5 else b,u,tau)
            y=integrate(field,o,z)
            g=[torch.autograd.grad(y[:,i].sum(),(a,b),retain_graph=(i==0)) for i in range(2)]
            for ch,sl in [('x',slice(0,2)),('m',slice(2,4))]:
                early,late=[torch.stack([g[i][j][:,sl] for i in range(2)]) for j in range(2)]
                ratio=float(early.norm()/(early.norm()+late.norm()))
                self.assertAlmostEqual(float(rec[ch+'_early']),ratio,10)
                self.assertAlmostEqual(float(rec[ch+'_rms']),float((early+late).square().mean().sqrt()),10)
