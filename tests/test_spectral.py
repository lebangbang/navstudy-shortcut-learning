from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from navstudy.data import expert_log
from navstudy.design import SEEDS, Spec
from navstudy.evaluate import Evaluation, ID, REV, ROT
from navstudy.experiments import read_rows
from navstudy.scale_methods import initial_model
from navstudy.spectral_linear import system, eigenvalues, response, peak_and_crossing, K, V
from navstudy.spectral_network import design, PLAN, PROBES, measure, STEPS, CHECKPOINTS
from navstudy.spectral_summary import event
from navstudy.world import DEFAULT, scenarios

ROOT = Path(__file__).resolve().parents[1]/"results/spectral"


class SpectralTests(unittest.TestCase):
    def test_flow_matches_direct_diagonalization(self):
        for c in (.15,.5,1.):
            for sigma in (0.,.0125,.2):
                for p in (0.,.1,.5,1.):
                    h,b = system(c,sigma,p)
                    w = np.array([K/c,0.])
                    np.testing.assert_allclose(h@w,b)
                    values,vec = np.linalg.eigh(h)
                    for t in (0.,1.,10.,1e4):
                        direct = w-vec@(np.exp(-t*values)*(vec.T@w))
                        self.assertAlmostEqual(direct[1]/K,float(response(t,*eigenvalues(c,sigma,p),p)),places=9)

    def test_peak_and_decay(self):
        for s in (.025,.0125,.00625):
            lo,hi = eigenvalues(.15,s,0.)
            t,top,end,state = peak_and_crossing(lo,hi,0.)
            self.assertEqual(state,"crossed")
            self.assertGreater(top,response(t-1,lo,hi,0.))
            self.assertGreater(top,response(t+1,lo,hi,0.))
            self.assertAlmostEqual(response(end,lo,hi,0.),.1)
        self.assertEqual(peak_and_crossing(0,1.1,0)[3],"no_decay")
        self.assertEqual(peak_and_crossing(.2,.2,1)[3],"below")

    def test_singular_path_and_uniform_bound(self):
        t = 1e7
        for c in (.15,.5,1.):
            self.assertAlmostEqual(response(t,*eigenvalues(c,1/t,0.),0.),1/(1+c*c),places=6)
            self.assertLess(response(t,*eigenvalues(c,.025,0.),0.),1e-10)
            for p in (.01,.1,.5,1.):
                floor = c*c*p*(1-p+V)/(c*c+(1-p)*1.04+p*V)
                for s in np.linspace(0,.2,41):
                    self.assertGreaterEqual(np.linalg.eigvalsh(system(c,s,p)[0])[0],floor)

    def test_censoring_and_recrossing(self):
        def summary(values):
            return event([dict(step=i,S=v) for i,v in enumerate(values)])
        self.assertEqual(summary([0,.05,.01])["status"],"below")
        self.assertEqual(summary([0,.6,.4])["status"],"censored")
        row = summary([0,.6,.08,.11,.09,.08,.01])
        self.assertEqual((row["first"],row["sustained"]),(2,4))
        self.assertEqual(summary([0,.6,.09,.08])["sustained"],"")

    def test_all_run_records(self):
        meta = json.loads((ROOT/"network/config.json").read_text())
        self.assertEqual(meta["plan_sha256"],sha256(PLAN.read_bytes()).hexdigest())
        self.assertEqual(len(read_rows(ROOT/"stats/traces.csv")),len(PROBES)*len(SEEDS)*len(design()))
        for seed in SEEDS:
            folder = ROOT/"network/seeds"/str(seed)
            loss = np.load(folder/"loss.npy")
            self.assertEqual(loss.shape,(19,STEPS,2))
            self.assertTrue(np.isfinite(loss).all())
            data = expert_log(320,971000+seed)
            with np.load(folder/"log_0.025.npz") as saved:
                np.testing.assert_array_equal(data.obs,saved["obs"])
            with np.load(folder/"paired.npz") as saved:
                self.assertEqual(saved["order"].shape,(STEPS,192))
                np.testing.assert_array_equal(saved["start"],scenarios(320,972000+seed).start)
            for s in (0,.00625,.0125,.05,.1,.2):
                with np.load(folder/f"log_{s:g}.npz") as saved:
                    np.testing.assert_array_equal(saved["action"],data.action)
                    np.testing.assert_array_equal(saved["obs"][:,:2],data.obs[:,:2])

    def test_replay_all_final_weights(self):
        torch.set_num_threads(1)
        for seed in SEEDS:
            folder = ROOT/"network/seeds"/str(seed)
            scene = scenarios(320,972000+seed)
            diagnostic = scenarios(512,973000+seed)
            x = torch.from_numpy(diagnostic.goal-diagnostic.start)
            evaluator = Evaluation(scene,(ID,ROT,REV))
            for row in read_rows(folder/"traces.csv"):
                if int(row["step"])!=STEPS:
                    continue
                archive = torch.load(folder/(row["fit"]+".pt"),map_location="cpu",weights_only=True)
                self.assertEqual(set(CHECKPOINTS),set(archive["states"]))
                spec = Spec(**archive["spec"])
                log = expert_log(320,971000+seed,replace(DEFAULT,marker_noise=spec.noise))
                obs = torch.from_numpy(log.obs)
                model = initial_model(spec,obs,975000+seed)
                model.load_state_dict(archive["states"][STEPS])
                result = measure(model,obs,torch.from_numpy(log.action),x,evaluator)
                for k,v in result.items():
                    self.assertAlmostEqual(v,float(row[k]),places=5)
