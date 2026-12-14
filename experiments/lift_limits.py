"""Headroom above frozen feedback and pathwise impossibility under the action cap."""
from beam_stage1 import Beam, limits, write_json
from beam_stage2 import CASES, SEEDS, N, beam
from scipy.optimize import linprog
from scipy.stats import beta, norm
from pathlib import Path
from time import perf_counter
import argparse, hashlib, json, platform, subprocess, sys
import numpy as np
import scipy


def clearance_matrix(b, noise):
    # Excluding the known-safe initial point, e + M u stacks all 128 x 4 excesses.
    z = np.tile(b.x0,(noise.shape[1],1))
    A = np.zeros((b.d,b.N))
    M, e = [], []
    for i,w in enumerate(noise):
        A = b.Fs@A
        A[:,i//b.sub] += b.Ds
        z = z@b.Fs.T+w
        M.append(b.C@A)
        e.append(z@b.C.T-limits((i+1)*b.h/b.sub))
    return np.vstack(M),np.hstack(e)


def certify(M,e,cap,safe):
    # Each nonnegative simplex vector q yields min_u max_l(e+Mu)_l >= q'e-a||M'q||_1.
    # Single-row certificates screen easy cases. Do not infer impossibility from
    # an infeasible solver status. Validate the actual dual witness numerically.
    tol = 1e-8
    best = (e-cap*np.abs(M).sum(1)).max(1)
    assert not np.any((best>tol)&safe)
    feasible = safe.copy()
    k = M.shape[1]
    mat = np.column_stack([M,-np.ones(len(M))])
    bounds = [(-cap,cap)]*k+[(None,None)]
    c = np.r_[np.zeros(k),1.]
    ids = np.where(~safe & (best<=tol))[0]
    for i in ids:
        fit = linprog(c,A_ub=mat,b_ub=-e[i],bounds=bounds,method='highs',
                      options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        if not fit.success:
            raise RuntimeError(fit.message)
        q = np.maximum(-fit.ineqlin.marginals,0.)
        q /= q.sum()
        best[i] = max(best[i],q@e[i]-cap*np.abs(q@M).sum())
        feasible[i] = np.max(e[i]+M@np.clip(fit.x[:k],-cap,cap))<=0
    assert not np.any((best>tol)&feasible)
    return best,feasible,len(ids)


def run(args,case):
    tic = perf_counter()
    root = args.trial/case
    meta = json.loads((root/'meta.json').read_text())
    b = beam(case)
    assert meta['model']==b.info()
    noise = b.noise(meta['paths'],meta['seed'])
    digest = hashlib.sha256(noise.tobytes()).hexdigest()
    tag = 'd4_s%g_c%g' % CASES[case]
    assert digest==meta['hash']==json.loads((args.grid/'run.json').read_text())['results'][tag]['noise_hash']
    with np.load(args.grid/(tag+'.npz')) as f:
        lower = f['dual_lower']
        assert np.allclose(f['cost']-f['dual_gap'],lower)
    values = []
    safe = np.zeros(len(lower),dtype=bool)
    for s in SEEDS:
        with np.load(root/f'nominal_one_{s}.npz') as f:
            values.append(f['cost'])
            safe |= f['hit']==0
    net = np.mean(values,axis=0)
    for m in ('det','gauss','cov'):
        with np.load(root/f'nominal_{m}_16_lq_0.npz') as f:
            safe |= f['hit']==0
    M,e = clearance_matrix(b,noise)
    # Independent replay of a recorded feasible feedback trajectory.
    with np.load(args.grid/(tag+'.npz')) as f:
        act = f['actions']
        assert np.max(abs(act))<=b.cap+1e-9
        excess = np.max(e+act.T@M.T,axis=1)
        np.testing.assert_allclose(np.maximum(excess,0),f['peak'],atol=1e-12)
        safe |= excess<=0
    dual,feasible,nlp = certify(M,e,b.cap,safe)
    impossible = dual>1e-8
    n,count = len(lower),int(impossible.sum())
    # One-sided simultaneous limits across cases, separately for each outcome family.
    alpha = .05/len(CASES)
    rate = beta.ppf(alpha,count,n-count+1) if count else 0.
    ratio = lower.mean()/net.mean()
    se = np.std(lower-ratio*net,ddof=1)/np.sqrt(n)/net.mean()
    row = dict(case=case, paths=n, seed=meta['seed'], hash=digest, mean_net=net.mean(),
               mean_dual=lower.mean(), max_extra_pct_est=100*(1-ratio),
               max_extra_pct_upper=100*(1-ratio+norm.isf(alpha)*se),
               impossible=count, undecided=int((~impossible & ~feasible).sum()),
               lp_count=nlp, impossible_pct=100*count/n, impossible_pct_lower=100*rate,
               min_cert=float(dual[impossible].min()) if count else None,elapsed_s=perf_counter()-tic)
    np.savez_compressed(args.out/(case+'.npz'),dual_margin=dual,feasible=feasible,
                        net=net,lower=lower,impossible=impossible)
    print(row,flush=True)
    return row


def main(argv):
    p=argparse.ArgumentParser()
    for key in ['trial','grid','out']:
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args(argv)
    args.out.mkdir(exist_ok=False,parents=True)
    report = dict(command=subprocess.list2cmdline(['python',*sys.argv]),python=sys.version,
                  os=platform.platform(),seeds=SEEDS, numpy=np.__version__,scipy=scipy.__version__,
                  sources={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
                           for f in ['lift_limits.py','beam_stage1.py','beam_stage2.py']},rows=[])
    for case in CASES:
        report['rows'].append(run(args,case))
        write_json(args.out/'report.json',report)
