"""Population theory and independent RK4 / discrete descent checks."""
import argparse
import math
from pathlib import Path
import numpy as np

from .experiments import dump, write_rows

K = 2.15
V = 1/3 + .025**2
THRESHOLD = .1
SCALES = (.15,.5,1.)
SIGMAS = (0.,)+tuple(.2/2**j for j in range(8))
PROBS = (0.,.01,.1,.5,1.)
ETA = .1


def system(c, sigma, p):
    d = (1-p)*(1+sigma**2)+p*V
    h = np.array([[c*c,c*(1-p)],[c*(1-p),d]])
    return h, np.array([c,1-p])*K


def eigenvalues(c, sigma, p):
    h,_ = system(c,sigma,p)
    large = (h.trace()+np.hypot(h[0,0]-h[1,1],2*h[0,1]))/2
    det = c*c*((1-p)*sigma**2+p*(1-p)+p*V)
    return det/large, large


def response(t, small, large, p):
    """Normalized w_m/k. Handle a diagonal Hessian before dividing by a gap."""
    t = np.asarray(t)
    if p==1:
        return np.zeros_like(t,dtype=float)
    gap = large-small
    return (1-p)*np.exp(-small*t)*(-np.expm1(-gap*t))/gap


def peak_and_crossing(small, large, p):
    if p==1:
        return 0.,0.,None,"below"
    if small==0:
        return None,1/large,None,"no_decay"
    peak = math.log(large/small)/(large-small)
    maximum = float(response(peak,small,large,p))
    if maximum<=THRESHOLD:
        return peak,maximum,None,"below"
    left,right = peak,peak+1/small
    while response(right,small,large,p)>THRESHOLD:
        right *= 2
    for _ in range(65):
        mid = (left+right)/2
        if response(mid,small,large,p)>THRESHOLD:
            left = mid
        else:
            right = mid
    return peak,maximum,right,"crossed"


def discrete_crossing(h, b, upper):
    # A homogeneous coordinate computes n *actual* full-gradient updates exactly
    # up to floating point roundoff, without using the eigendecomposition.
    update = np.eye(3)
    update[:2,:2] -= ETA*h
    update[:2,2] = ETA*b
    def strength(n):
        return np.linalg.matrix_power(update,n)[1,2]/K
    left,right = 0,math.ceil(2*upper/ETA)
    while strength(right)>THRESHOLD:
        right *= 2
    # Locate an interior value above threshold by scanning powers of two.
    for j in range(right.bit_length()):
        n = 2**j
        if n<right and strength(n)>THRESHOLD:
            left = n
            break
    if not left:
        raise ValueError("No above-threshold sample in discrete check")
    while right-left>1:
        mid = (right+left)//2
        if strength(mid)>THRESHOLD:
            left = mid
        else:
            right = mid
    return right


def rk_check(h, b, small, large, p):
    # Direct RK4 integration of both coordinates over [0,30].
    w = np.zeros(2)
    dt = .02
    records = []
    for step in range(1501):
        if step%10==0:
            t = step*dt
            exact = float(response(t,small,large,p))
            records.append(dict(t=t,numerical=w[1]/K,formula=exact,
                                error=abs(w[1]/K-exact)))
        k1 = b-h@w
        k2 = b-h@(w+dt*k1/2)
        k3 = b-h@(w+dt*k2/2)
        k4 = b-h@(w+dt*k3)
        w += dt*(k1+2*k2+2*k3+k4)/6
    return records


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    data, rk, paths, limits, exponents = [],[],[],[],[]
    for c in SCALES:
        for p in PROBS:
            floor = c*c*p*(1-p+V)/(c*c+(1-p)*(1+.2**2)+p*V)
            for sigma in SIGMAS:
                h,b = system(c,sigma,p)
                low,high = eigenvalues(c,sigma,p)
                key = dict(c=c,p=p,sigma=sigma)
                tp,maximum,tau,status = peak_and_crossing(low,high,p)
                ref = np.linalg.eigvalsh(h)
                assert low+1e-14>=floor and np.allclose([low,high],ref,atol=1e-14,rtol=1e-13)
                nd = discrete_crossing(h,b,tau) if tau is not None and p==0 else None
                ridge = np.linalg.solve(h+.015*np.eye(2),b)[1]/K
                theory = (1-p)*.015/((c*c+.015)*(h[1,1]+.015)-h[0,1]**2)
                assert abs(ridge-theory)<1e-12
                asym = ((1+c*c)/c**2 * math.log(1/((1+c*c)*THRESHOLD)) if p==0 else None)
                data.append(dict(**key,small=low,large=high,uniform_floor=floor,
                    peak_t=tp,peak_or_sup=maximum,decay_t=tau,status=status,gd_step=nd,
                    gd_time=nd*ETA if nd else None,rescaled=tau*sigma**2 if tau else None,
                    asymptotic_constant=asym,ridge_normalized=ridge))
                rk.extend(dict(**key,**row) for row in rk_check(h,b,low,high,p))
                times = np.r_[0.,np.geomspace(.01,1e9,331)]
                for t,value in zip(times,response(times,low,high,p)):
                    paths.append(dict(**key,t=t,S=value))
            if p==0:
                tail = [r for r in data if r["c"]==c and r["p"]==0][-4:]
                for metric in ("decay_t","gd_time"):
                    slope = np.polyfit(np.log([r["sigma"] for r in tail]),
                                       np.log([r[metric] for r in tail]),1)[0]
                    exponents.append(dict(c=c,metric=metric,slope=slope,n=4))
        for t in np.geomspace(10,1e9,81):
            for label,s in (("fixed",.025),("zero",0.),("diagonal",1/t)):
                for p in (0.,.5):
                    low,high = eigenvalues(c,s,p)
                    limits.append(dict(c=c,t=t,path=label,sigma=s,p=p,S=float(response(t,low,high,p))))
    for name,rows in [("spectrum",data),("rk4",rk),("trajectories",paths),("limits",limits),("slopes",exponents)]:
        write_rows(out/(name+".csv"),rows)
    dump(out/"config.json",dict(k=K,v=V,threshold=THRESHOLD,eta=ETA,c=SCALES,sigma=SIGMAS,
         p=PROBS,rk4_step=.02,rk4_end=30,lambda_control=.015,max_error=max(r["error"] for r in rk)))
    print("RK4 max error",max(r["error"] for r in rk),exponents)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    run(parser.parse_args().out)
