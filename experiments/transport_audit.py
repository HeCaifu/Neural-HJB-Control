"""Matched-action PD, MPC with a nonneural terminal, and paired summaries for the pilot."""
import argparse
import json
import sys
from pathlib import Path
import time
import platform
import hashlib
import subprocess

import numpy as np
import torch
import scipy
import transport_probe as t


class CupTerminal(t.Problem):
    def value(self, nets, k, x, s, mode, h=None):
        if k == t.N:
            return x.new_ones(len(x))
        q = [self.interp(self.single[j, k, s].amax(1), x[:, 2*j:2*j+2]) for j in range(2)]
        return q[0]*q[1]


def discrete_pd(p, data, gains):
    x, noise = data
    A, B, C = p.maps[noise.shape[1]]
    ok = torch.ones(len(x), dtype=torch.bool)
    for z in noise:
        a = (-(gains[0]*x[:, 0]+gains[1]*x[:, 1])).clamp(-1, 1).round()
        for xi in z:
            mid = x @ A+a[:, None]*B
            x = (mid + xi @ C) @ A+a[:, None]*B
            ok &= p.safe(mid) & p.safe(x)
    return ok.numpy()


def main(argv):
    parser = argparse.ArgumentParser()
    for flag in ('beam', 'cups', 'out'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(command=subprocess.list2cmdline(['python', *sys.argv]), python=platform.python_version(),
                  torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                  cpu=platform.processor(), threads=1, source_sha256=hashlib.sha256(
                      Path(__file__).read_bytes()).hexdigest())
    extra = {}
    for name, src in [('beam', args.beam), ('cups', args.cups)]:
        c = json.loads((src/'run.json').read_text())
        assert c['task'] == name
        assert hashlib.sha256(Path(t.__file__).read_bytes()).hexdigest()==c['source_sha256']
        raw = np.load(src/'paired.npz')
        n = c['n']
        results = {}
        for key in raw:
            assert np.allclose(raw[key].mean(1), c['rates'][key])
            key2 = key[4:] if key[:3].isdigit() else key
            results.setdefault(key2, []).append(raw[key])
        rates = {k: np.mean(v, 0) for k, v in results.items()}
        p = t.Problem(name) if name=='beam' else CupTerminal(name)
        info = report[name] = dict(seeds=c['seeds'], n=n, plan=c['plan_seed'], fine=c['fine_seed'])
        samples = [t.paths(p, c['plan_seed'], n, 1), t.paths(p, c['fine_seed'], n, 4)]
        if p.beam:
            grid = list(t.itertools.product((0., .5, 1., 2., 4.), (.5, 1., 2., 4., 8.)))
            valid = t.paths(p, c['validation_seed'], 2048, 1)
            best = max(grid, key=lambda g: discrete_pd(p, valid, g).sum())
            info.update(pd_grid=grid, selected=best, validation_seed=c['validation_seed'])
            rates['PD3'] = extra['PD3'] = np.stack([discrete_pd(p, sample, best) for sample in samples])
            comparisons = [('bound','plain'), ('bound','PD3'), ('bound_grad','PD3'),
                           ('bound_grad','plain_grad'), ('bound_MPC2','MPC2'), ('bound','PD')]
        else:
            p.build_single()
            rates['table_MPC2'] = extra['table_MPC2'] = np.stack([
                t.simulate(p, sample, 'hybrid', True).numpy() for sample in samples])
            q = p.actions(None, 0, samples[0][0], (0,0), '', 2)
            info['MPC_tie_initial'] = float((q.amax(1)==q.amin(1)).float().mean())
            comparisons = [('conflict','plain'), ('conflict_MPC2','plain_MPC2'),
                           ('conflict','single_product'), ('conflict_MPC2','table_MPC2')]
        info['rates'] = {k: r.mean(1).tolist() for k, r in rates.items()}
        info['paired'] = {}
        for a,b in comparisons:
            diff = rates[a].astype(float)-rates[b]
            m = diff.mean(1)
            e = 1.96*diff.std(1, ddof=1)/n**.5
            info['paired'][a+' minus '+b] = np.stack((m,m-e,m+e), axis=1).tolist()
        print(name, info['rates'], info['paired'], info.get('MPC_tie_initial'))
    report['seconds']=time.perf_counter()-start
    np.savez_compressed(args.out/'paired.npz', **extra)
    (args.out/'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
