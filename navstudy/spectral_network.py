"""Paired finite-budget transfer tests with the original bounded Gaussian policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .augment import replace_marker
from .data import expert_log
from .design import BATCH, CHECKPOINTS, LR, SEEDS, Spec, probes
from .evaluate import Evaluation, ID, REV, ROT
from .experiments import dump, write_rows
from .losses import kl, l2, nll
from .scale_methods import initial_model
from .train import batches
from .world import DEFAULT, scenarios

NOISES = (0., .00625, .0125, .025, .05, .1, .2)
STEPS = 2600
PROBES = sorted(set(probes(STEPS)) | {5,10,15,20})
K = DEFAULT.expert_gain
PLAN = Path(__file__).resolve().parents[1]/"docs/spectral-plan.md"


def design():
    grid = [(.15, s, p, 0.) for s in NOISES for p in (0., .5)]
    grid += [(.5, s, 0., 0.) for s in (.025,.05,.1)]
    grid += [(.15, .025, p, .015) for p in (0., .5)]
    return grid


@torch.no_grad()
def measure(model, obs, action, x, evaluator):
    plus = model(torch.cat((x,x),1))
    minus = model(torch.cat((x,-x),1))
    diff = (plus[0]-minus[0])/2
    strength = (diff.norm()/x.norm()/K).item()
    projection = ((diff*x).sum()/x.square().sum()/K).item()
    gap = (plus[0].tanh()-minus[0].tanh()).norm(dim=1).mean().item()
    divergence = (.5*(kl(plus,minus)+kl(minus,plus))).mean().item()
    tests = evaluator.rollout(model)
    return dict(S=strength, signed=projection, gap=gap, sym_kl=divergence,
                train_nll=nll(model(obs),action).mean().item(),
                **{row["shift"]:row["success"] for row in tests})


def run_seed(out, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = out/"seeds"/str(seed)
    folder.mkdir(parents=True)
    test = scenarios(320,972000+seed)
    probe = scenarios(512,973000+seed)
    x = torch.from_numpy(probe.goal-probe.start)
    evaluator = Evaluation(test,(ID,ROT,REV))
    logs = {s:expert_log(320,971000+seed,replace(DEFAULT,marker_noise=s)) for s in NOISES}
    clean = logs[0.]
    for s,log in logs.items():
        assert np.array_equal(log.action,clean.action)
        assert np.array_equal(log.obs[:,:2],clean.obs[:,:2])
        log.save(folder/f"log_{s:g}.npz")
    order = batches(torch.from_numpy(clean.obs),STEPS,974000+seed)
    np.savez_compressed(folder/"paired.npz",order=order.numpy(),probe=x.numpy(),**vars(test))
    rows, runs = [], []
    loss = np.empty((len(design()),STEPS,2),dtype=np.float64)
    for index,(c,s,p,lam) in enumerate(design()):
        start = perf_counter()
        tag = f"fit{index:02}"
        info = dict(seed=seed,fit=tag,c=c,sigma=s,p=p,lam=lam)
        spec = Spec(c=c,lam=lam,noise=s,augmentation="inplace" if p else "none")
        obs = torch.from_numpy(logs[s].obs)
        action = torch.from_numpy(logs[s].action)
        model = initial_model(spec,obs,975000+seed)
        optimizer = torch.optim.Adam(model.parameters(),lr=LR,weight_decay=0.,foreach=True)
        rng = torch.Generator().manual_seed(976000+seed)
        positions = torch.arange(int(BATCH*p))
        checkpoints = {}
        last = 0
        for step in PROBES:
            for t in range(last,step):
                batch, label = obs[order[t]],action[order[t]]
                if p:
                    batch = replace_marker(batch,positions,rng)
                likelihood = nll(model(batch),label).mean()
                objective = likelihood + .5*lam*l2(model,c,False) if lam else likelihood
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
                loss[index,t] = likelihood.item(),objective.item()
            last = step
            rows.append(dict(**info,step=step,inputs=step*BATCH,
                             **measure(model,obs,action,x,evaluator)))
            if step in CHECKPOINTS:
                checkpoints[step] = {k:v.detach().clone() for k,v in model.state_dict().items()}
        torch.save(dict(spec=asdict(spec),states=checkpoints),folder/f"{tag}.pt")
        runs.append(dict(**info,rows=len(obs),wall_s=perf_counter()-start))
        print(seed,tag,"complete",flush=True)
    assert np.isfinite(loss).all()
    np.save(folder/"loss.npy",loss)
    write_rows(folder/"traces.csv",rows)
    write_rows(folder/"runs.csv",runs)


def run(out, workers):
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"config.json",dict(seeds=SEEDS,steps=STEPS,probes=PROBES,checkpoints=CHECKPOINTS,
        batch=BATCH,lr=LR,optimizer="Adam, weight_decay=0, explicit L2",env=asdict(DEFAULT),
        grid_c_sigma_p_lambda=design(),threshold=.1,plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
        streams_add_seed=dict(train=971000,test=972000,probe=973000,order=974000,init=975000,replace=976000),
        torch=str(torch.__version__),numpy=np.__version__,workers=workers))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_seed,out,seed) for seed in SEEDS]
        for future in futures:
            future.result()
    dump(out/"complete.json",dict(fits=len(SEEDS)*len(design()),steps_per_fit=STEPS))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    run(args.out,args.workers)
