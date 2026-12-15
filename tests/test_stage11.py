import unittest
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from navstudy.stage11_train import exchange, PLAN, METHODS, SIGMAS, SEEDS, STEPS, PROBES, origin, design
from navstudy.stage11_theory import allocation
from navstudy.stage11_effect import effects, split_step, energy
from navstudy.stage11_norm import rescale
from navstudy.stage11_summary import numeric
from navstudy.spectral_summary import event
from navstudy.spectral_network import K
from navstudy.policy import Policy

ROOT=PLAN.parents[1]/"results/stage11"


class TestStage11(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(143)

    def test_orthogonal(self):
        w=torch.randn(48,4,dtype=torch.float64)
        e=exchange(w,.15)
        self.assertLess(float((exchange(e,.15)-e).abs().max()),1e-14)
        self.assertLess(abs(float((e*(w-e)).sum())),1e-13)
        self.assertLess(float((.15*e[:,:2]+e[:,2:]).abs().max()),1e-14)

    def test_linear_interpolation(self):
        for c in (.15,.5,1.,2.):
            self.assertAlmostEqual(allocation(c,1),1/(1+c))
            self.assertAlmostEqual(allocation(c,0),1/(1+c*c))
        self.assertLess(allocation(.15,2),allocation(.15,1))
        self.assertGreater(allocation(2,2),allocation(2,1))
        self.assertLess(max(r["error"] for r in numeric(ROOT/"theory/allocation.csv")),1e-6)
        for r in numeric(ROOT/"theory/precondition.csv"):
            self.assertLessEqual(r["norm"],r["bound"]+1e-11)

    def test_step_energy_and_integral(self):
        model=Policy().double()
        model.gain[:2]=.15
        v=torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        x=torch.randn(64,2,dtype=torch.float64)
        obs=torch.cat([torch.cat((x,x),1),torch.cat((x,-x),1)])
        den=4*K*K*x.square().sum()
        true=model(obs)[0].chunk(2)
        self.assertAlmostEqual(float(energy(v,obs*model.gain,den)),
                               float((true[0]-true[1]).square().sum().detach()/den))
        step=.001*torch.randn_like(v)
        self.assertTrue(torch.allclose(split_step(step,.15).sum(0),step))
        e=effects(v,step,.15,obs*model.gain,den)
        self.assertLess(abs(e["int_residual"]),1e-13)
        d=split_step(step,.15)[0]
        def f(a):
            return energy(v+a*d,obs*model.gain,den)
        self.assertAlmostEqual(float((f(1e-4)-f(-1e-4))/2e-4),e["I_E"],places=10)

    def test_no_false_event(self):
        r=event([dict(step=t,S=y) for t,y in enumerate((.01,.8,.7,.6))])
        self.assertEqual((r["first"],r["censored"]),("",1))
        self.assertEqual(event([dict(step=t,S=.05) for t in range(4)])["below"],1)

    def test_collinear_trajectories(self):
        rows=list(numeric(ROOT/"theory/double_train.csv"))
        self.assertEqual(len(rows),1010)
        self.assertLess(max(r["nll_max"] for r in rows),1e-10)
        self.assertGreater(max(r["reverse_mu_rmse"] for r in rows),.001)
        rows=list(numeric(ROOT/"theory/reconstruction.csv"))
        self.assertEqual(len(rows),len(PROBES)*25)
        self.assertLess(max(r["mu_max"]+r["ell_max"] for r in rows),1e-12)

    def test_archived_pairing(self):
        config=json.loads((ROOT/"config.json").read_text())
        self.assertEqual(config["plan_sha256"],sha256(PLAN.read_bytes()).hexdigest())
        r=list(numeric(ROOT/"runs.csv"))
        self.assertEqual(len(r),len(SEEDS)*len(SIGMAS)*len(METHODS))
        self.assertEqual(sum(x["matched_history"] for x in r),40)
        for seed in SEEDS:
            target=np.load(origin(seed)/"loss.npy")
            for s in SIGMAS:
                for m in METHODS:
                    path=ROOT/str(seed)/f"{s:g}"/m
                    loss=np.load(path/"loss.npy")
                    self.assertEqual(loss.shape,(STEPS,))
                    self.assertTrue(np.isfinite(loss).all())
                    if m in ("adam","aug"):
                        j=design().index((.15,s,.5 if m=="aug" else 0.,0.))
                        np.testing.assert_array_equal(loss,target[j,:,0])
                    rows=list(numeric(path/"trace.csv"))
                    self.assertEqual([v["step"] for v in rows],PROBES)
                    self.assertTrue(all(0<=v[k]<=1 for v in rows for k in ("id","rotate","reverse")))

    def test_local_norm_controls(self):
        w=torch.randn(48,4,dtype=torch.float64)
        a,q=rescale(w,.15,"angle")
        b,_=rescale(w,.15,"length")
        self.assertTrue(torch.allclose(a*q,w+exchange(w,.15)))
        self.assertTrue(torch.allclose(b,w*q))
        for seed in SEEDS:
            for m in ("angle","length"):
                loss,n,r,actual=np.load(ROOT/"norm"/str(seed)/(m+".npy")).T
                np.testing.assert_allclose(actual,n if m=="angle" else r*n,atol=5e-7)

    def test_effect_records(self):
        data=list(numeric(ROOT/"stats/effects.csv"))
        self.assertEqual(len(data),40*(len(PROBES)-1))
        self.assertLess(max(abs(r["int_residual"]) for r in data),1e-12)
        fresh=list(numeric(ROOT/"stats/fresh.csv"))
        self.assertEqual(len(fresh),960)
        self.assertEqual(len({(r["seed"],r["sigma"],r["method"],r["step"]) for r in fresh}),960)
