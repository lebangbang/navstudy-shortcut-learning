import json
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np
import torch

from navstudy.data import expert_action, expert_log
from navstudy.design import Spec, formal_plan
from navstudy.evaluate import Evaluation, FOUR_SHIFTS
from navstudy.policy import Policy
from navstudy.stage0 import expert_run
from navstudy.stage8_frozen import load_policy
from navstudy.stage8_train import design, fingerprint
from navstudy.world import DEFAULT, Scenarios, extend, observe, sample_radius, scenarios, transition


HISTORY = Path(__file__).resolve().parents[1]/"results/history/formal"


class Fixtures(unittest.TestCase):
    def test_default_reproduces_archived_four_dimensional_arrays(self):
        folder = HISTORY/"seeds/17"
        if not folder.exists():
            self.skipTest("Bundled archival arrays are required for the historical regression.")
        for build, path, seed in ((scenarios,"scene_mask0.npz",871017),
                                  (expert_log,"log_mask0_noise0.025.npz",851017)):
            with np.load(folder/path) as saved:
                for name, value in vars(build(320,seed)).items():
                    np.testing.assert_array_equal(value,saved[name])

    def test_dynamics_do_not_rotate_or_clip_position(self):
        pos = np.array([[2.,-4.]], dtype=np.float32)
        np.testing.assert_allclose(transition(pos,np.array([[2.,.5]])),[[2.2,-3.9]])

    def test_marker_intervention_does_not_change_true_features_or_expert(self):
        scene = scenarios(16,17)
        x = scene.goal-scene.start
        obs = [observe(x,scene.jitter[0],scene.distractor[0],
                       rho=s.rho,rotate=s.rotate,gain=s.gain) for s in FOUR_SHIFTS]
        self.assertTrue(any(not np.array_equal(obs[0][:,2:],a[:,2:]) for a in obs[1:]))
        innovation = np.random.default_rng(91).standard_normal(x.shape)
        for a in obs:
            self.assertEqual(a.shape,(16,4))
            np.testing.assert_array_equal(a[:,:2],x)
            np.testing.assert_array_equal(expert_action(a[:,:2],innovation),expert_action(x,innovation))

    def test_only_four_dimensional_models_and_scale_once(self):
        specs = [spec for methods in formal_plan(.003).values() for spec,_ in methods.values()]
        specs += [s for _,_,_,s,_ in design()[1]]
        x = torch.ones(5,4)
        for architecture in {s.architecture for s in specs}:
            model = Policy(4,architecture)
            self.assertEqual(model(x)[0].shape,(5,2))
            with self.assertRaises((RuntimeError,ValueError)):
                model(torch.ones(5,5))
        x = np.ones((3,2))
        np.testing.assert_allclose(observe(x,x*0,x*0,c=.15),np.tile([.15,.15,1.,1.],(3,1)))

    def test_prefix_and_repeated_runs_in_both_policy_modes(self):
        torch.manual_seed(1)
        model=Policy(4,"shared")
        base=scenarios(24,17)
        short=extend(base,20,17)
        long=extend(base,100,17)
        for a,b in ((short.jitter,long.jitter),(short.distractor,long.distractor)):
            np.testing.assert_array_equal(a,b[:20])
        for seed in (None,885017):
            small=Evaluation(short,FOUR_SHIFTS,replace(DEFAULT,test_horizon=20)).rollout(model,seed,trace=True)
            big=Evaluation(long,FOUR_SHIFTS,replace(DEFAULT,test_horizon=100)).rollout(model,seed,trace=True,horizons=(20,))
            np.testing.assert_array_equal(small["positions"],big["positions"][:21])
            self.assertEqual(small["snapshots"][20],big["snapshots"][20])
            success=[(big["arrival"]<=t).mean() for t in range(101)]
            self.assertTrue(np.all(np.diff(success)>=0))

    def test_first_arrival_and_frozen_positions(self):
        start=np.array([[0.,0.],[0.,0.]],dtype=np.float32)
        goal=np.array([[.2,0.],[-.2,0.]],dtype=np.float32)
        scene=Scenarios(start,goal,np.zeros((4,2,2),np.float32),np.zeros((4,2,2),np.float32))
        class FixedPolicy:
            def act(self,obs,noise):
                return obs.new_tensor([1.,0.]).expand(len(obs),2)
        env=replace(DEFAULT,test_horizon=4)
        result=Evaluation(scene,FOUR_SHIFTS,env).rollout(FixedPolicy(),trace=True)
        np.testing.assert_array_equal(result["arrival"],np.tile([1,5],(4,1)))
        np.testing.assert_array_equal(result["positions"][1:,:,0],np.tile(goal[0],(4,4,1)))
        zeros=np.zeros((4,2,2),dtype=np.float32)
        arrivals,distance,*_=expert_run(scene,zeros,env,(1,4))
        for i,t in enumerate(arrivals):
            if t>0:
                self.assertLessEqual(distance[4][i],env.success_radius)

    def test_radius_transforms_and_bounds(self):
        u=np.array([0.,.5,1.])
        np.testing.assert_allclose(sample_radius(u,DEFAULT),[.26,.69,1.12])
        area=replace(DEFAULT,initial_distance_distribution="area")
        np.testing.assert_allclose(sample_radius(u,area)**2,[.26**2,(.26**2+1.12**2)/2,1.12**2])
        gaussian=replace(DEFAULT,initial_distance_distribution="gaussian")
        np.testing.assert_allclose(sample_radius(u,gaussian),[.26,.69,1.12])
        self.assertNotAlmostEqual(sample_radius(np.array([.15]),gaussian)[0],.26+.86*.15,places=3)

    def test_configs_propagate_and_training_identity_changes(self):
        slow=replace(DEFAULT,expert_gain=.6,train_horizon=2)
        longer=replace(slow,train_horizon=4)
        original=expert_log(24,17,slow)
        self.assertEqual(original.step.max(),1)
        self.assertEqual(expert_log(24,17,longer).step.max(),3)
        self.assertEqual(fingerprint(original),fingerprint(expert_log(24,17,slow)))
        self.assertNotEqual(fingerprint(original),fingerprint(expert_log(24,17,longer)))
        self.assertNotEqual(fingerprint(original),fingerprint(expert_log(24,17,replace(slow,marker_noise=.13))))
        self.assertNotEqual(Spec(),Spec(compensated=True))
        env=replace(DEFAULT,step_size=.4,test_horizon=27)
        self.assertEqual(scenarios(4,17,env).jitter.shape,(27,4,2))
        np.testing.assert_allclose(transition(np.zeros(2),np.ones(2),env),.4)

    def test_archived_checkpoint_accepts_four_channels(self):
        if not HISTORY.exists():
            self.skipTest("Bundled historical weights are required.")
        cfg=json.loads((HISTORY/"configuration.json").read_text(encoding="utf-8"))
        fit=cfg["stages"]["stage1"]["BC"]["fit"]
        model,_=load_policy(HISTORY/"seeds/17"/fit/"650.pt")
        self.assertEqual(model.act(torch.ones(3,4)).shape,(3,2))


if __name__ == "__main__":
    unittest.main()
