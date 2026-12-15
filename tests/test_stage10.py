import unittest
from hashlib import sha256
import json
import numpy as np
import torch
from navstudy.stage10_geometry import (inputs,diagnostic,basis,unit,behavior,forward,
                                        fisher,blocks,response)
from navstudy.stage10_replay import ROOT,PLAN,project,origin,setup
from navstudy.stage10 import PROBES,design
from navstudy.spectral_plots import numeric
from navstudy.design import SEEDS
from navstudy.policy import Policy

R=ROOT/"results/stage10"


class Stage10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup()
        cls.p=Policy().double()
        state=torch.load(origin(17)/"fit06.pt",weights_only=True)["states"][650]
        cls.p.load_state_dict(state)
        cls.c=float(cls.p.gain[0])
        cls.data=diagnostic(17)
        cls.x=cls.data[0]
        cls.d=unit(torch.arange(96,dtype=torch.float64).reshape(48,2)+1)

    def test_orthogonal_isometries(self):
        e=basis(self.d,self.c)
        h=basis(self.d,self.c,False)
        self.assertAlmostEqual((e*h).sum().item(),0.,places=13)
        self.assertAlmostEqual(e.norm().item(),1.,places=13)
        a,b=project(3*e-2*h,self.c)
        torch.testing.assert_close(a,3*self.d)
        torch.testing.assert_close(b,-2*self.d)

    def test_clean_invariance_and_degenerate_head(self):
        m=self.p
        obs=inputs(self.data)
        v=basis(self.d,self.c)
        for t in (-4.,1.,35.):
            torch.testing.assert_close(m(obs),forward(m,obs,m.net[0].weight+t*v),atol=2e-13,rtol=0)
        ge,gc=blocks(m,obs)
        self.assertEqual(ge.norm().item(),0.)
        self.assertGreater(gc.trace().item(),0.)
        deg=Policy().double()
        with torch.no_grad():
            deg.net[4].weight.zero_()
        self.assertEqual(next(blocks(deg,inputs(self.data,p=1))).norm().item(),0.)

    def test_behavior_and_quadratic_form(self):
        m=self.p
        d,n=behavior(m,self.x)
        grad=torch.autograd.grad(response(m,self.x),m.net[0].weight)[0]
        torch.testing.assert_close(project(grad,self.c)[0],n*d)
        obs=inputs(self.data,.025,.5)
        e=basis(d,self.c)
        def out(t):
            return torch.func.functional_call(m,{"net.0.weight":m.net[0].weight+t*e},(obs,))
        (_,ell),(dm,de)=torch.autograd.functional.jvp(out,torch.tensor(0.,dtype=torch.double),
                                                        torch.tensor(1.,dtype=torch.double))
        val=((dm*(-ell).exp()).square()+2*de.square()).sum(1).mean()
        with torch.no_grad():
            stats,_=fisher(m,obs,d)
        self.assertAlmostEqual(float(val),stats["kappa"],places=11)

    def test_cross_checks(self):
        rows=numeric(R/"stats/checks.csv")
        self.assertEqual(len(rows),112)
        for r in rows:
            self.assertLess(r["auto_error"],1e-12)
            self.assertLess(r["fd_error"],1e-8)
            self.assertLess(abs(r["fisher"]-r["quadrature"]),1e-10)
            self.assertLess(abs(r["hessian"]-r["hessian_fd"]),1e-5)
            self.assertLess(abs(r["S_fd"]-r["S_derivative"]),1e-7)

    def test_archives_and_replay(self):
        for name in ("replay","controls","diagnostics"):
            config=json.loads((R/name/"config.json").read_text())
            self.assertEqual(config["plan_sha256"],sha256(PLAN.read_bytes()).hexdigest())
            self.assertTrue((R/name/"complete.json").exists())
        for s in SEEDS:
            base=R/"replay"/str(s)
            self.assertEqual(len(numeric(base/"audit.csv")),len(design()))
            for i,_ in enumerate(design()):
                fit=f"fit{i:02}"
                with np.load(base/(fit+".npz")) as f:
                    rec=f["raw"]
                    self.assertEqual(rec.shape,(2600,2,48,4))
                    self.assertTrue(np.isfinite(rec).all())
                    checkpoints=torch.load(origin(s)/(fit+".pt"),weights_only=True)["states"]
                    delta=checkpoints[2600]["net.0.weight"]-checkpoints[0]["net.0.weight"]
                    np.testing.assert_allclose(rec[:,1].sum(0,dtype=np.float64),delta.numpy(),atol=2e-6)
            diag=R/"diagnostics"/str(s)
            with np.load(diag/"spectra.npz") as archive:
                for k,n in (("fixed",144),("trained",len(design())*len(PROBES))):
                    eig=archive[k]
                    self.assertEqual(eig.shape,(n,2,96))
                    self.assertTrue(np.all(np.diff(eig,axis=-1)>=0))
                    rows=numeric(diag/(k+".csv"))
                    np.testing.assert_allclose(eig[:,0].sum(1),[r["ex_trace"] for r in rows])
                    np.testing.assert_allclose(eig[:,1].sum(1),[r["co_trace"] for r in rows])

    def test_holdout_and_censoring(self):
        rows=numeric(R/"stats/prediction.csv")
        self.assertEqual(len(rows),85)
        for r in rows:
            training=[z for z in rows if z["seed"]!=r["seed"] and z["first"] and z["kappa"]]
            self.assertEqual(len(training),r["train_n"])
            self.assertAlmostEqual(r["A"],np.exp(np.mean([np.log(x["first"]*x["kappa"]) for x in training])))
            if r["status"]=="censored":
                self.assertEqual((r["first"],r["error"]),("",""))
            if r["kappa"]==0:
                self.assertEqual(r["pred"],"")

    def test_fixed_variance_gradient(self):
        rows=numeric(R/"stats/equivalence.csv")
        self.assertLess(max(r["max_grad_diff"] for r in rows if r["precision"]=="float64"),1e-13)
        for s in SEEDS:
            for r in numeric(R/"controls"/str(s)/"events.csv"):
                self.assertEqual(r["steps"],2600)
                self.assertEqual(r["inputs"],2600*r["rows"])
                self.assertEqual(r["finite"],1)
