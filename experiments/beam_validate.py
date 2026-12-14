"""Independent checks of transitions, MPC minima and the unrestricted LQ case."""
import argparse
from pathlib import Path
import subprocess
import sys
import hashlib
import numpy as np
import scipy
from scipy.special import ndtr
from scipy.optimize import minimize
from beam_stage1 import Beam, MPC, R, PENALTY, write_json


def check_transition(b):
    F = np.eye(b.d)
    D = np.zeros(b.d)
    W = np.zeros_like(F)
    for _ in range(b.sub):
        F = b.Fs@F
        D = b.Fs@D+b.Ds
        W = b.Fs@W@b.Fs.T+b.Ls@b.Ls.T
    diff = max(abs(F-b.F).max(),abs(D-b.D).max(),abs(W-b.W).max())
    assert diff<1.e-12
    return float(diff)


def independent_mpc(b,x,gauss):
    # Direct recursion of means & variances with no condensed prediction matrices.
    cov = np.zeros_like(b.A)
    std = []
    for _ in range(b.N):
        cov = b.F@cov@b.F.T+b.W
        std.append(np.sqrt((b.C@cov@b.C.T).diagonal()))
    def cost(u):
        y = x
        total = .5*b.h*R*(u@u)
        for k,a in enumerate(u):
            y = b.F@y+b.D*a
            z = b.C@y-b.edges[k+1]
            if gauss:
                s = std[k]
                risk = (z*z+s*s)*ndtr(z/s)+z*s*np.exp(-.5*(z/s)**2)/np.sqrt(2*np.pi)
            else:
                risk = z.clip(min=0)**2
            total += b.weights[k+1]*(.5*y@b.Q@y+PENALTY*risk.sum())
        return total+.5*y@b.G@y
    ref = minimize(cost,np.zeros(b.N),bounds=[(-b.cap,b.cap)]*b.N,method='SLSQP',
                   options=dict(ftol=1e-12,maxiter=500))
    assert ref.success,ref.message
    return cost,ref


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=False)
    import torch
    import beam_grid as grid
    cfg = argparse.Namespace(radius=6.,na=25,gh=7,device='cuda')
    meta = dict(command=subprocess.list2cmdline([sys.executable,*sys.argv]),seed=41729,
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                source={x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                        for x in Path(__file__).parent.glob('beam_*.py')},
                **grid.device_info(cfg.device))
    for d,n in [(2,97),(4,49)]:
        out = meta[str(d)] = {}
        b = Beam(d,.36,.35,16,8)
        out['transition_max_abs'] = check_transition(b)
        states = np.array([[.13,-.09,.06,.18],[-.32,.09,-.08,-.21],[0.,0.,0.,0.]])[:,:d]
        for stoch in [False,True]:
            ctl = MPC(b,stoch)
            us = ctl(0,states)
            results = []
            for i,x in enumerate(states):
                cost,ref = independent_mpc(b,x,stoch)
                results.append(dict(abs_first=float(abs(us[i]-ref.x[0])),
                                    abs_cost=float(abs(cost(ctl.last[i])-ref.fun))))
            assert max(r['abs_cost'] for r in results)<2.e-9
            out['gauss' if stoch else 'det'] = results
        # Input box is wide relative to all interior test states.
        b = Beam(d,.36,5.,16,8)
        grid.PENALTY = 0.
        with torch.inference_mode():
            table = grid.Table(b,n,cfg)
            val,probes = table.backward()
            rng = np.random.default_rng(41729)
            exact = []
            for k in (12,8,4,0):
                x = rng.uniform(-1,1,(128,d))*np.repeat(b.sd,2)
                exact.extend(np.column_stack((.5*((x@b.P[k])*x).sum(1)+b.offset[k],
                                               x@b.P[k]@b.b,-x@b.K[k])))
            exact = np.array(exact)
            assert abs(exact[:,2]).max()<b.cap
            rel = np.linalg.norm(probes-exact,axis=0)/np.linalg.norm(exact,axis=0)
            out['LQ'] = dict(n=n,V0=val,exact=b.offset[0],V0_rel=abs(val/b.offset[0]-1),
                             value_rel=rel[0],projected_grad_rel=rel[1],action_rel=rel[2])
            print(d,out,flush=True)
            assert max(rel)<.005
            del table
        grid.PENALTY = PENALTY
    write_json(a.out/'check.json',meta)
