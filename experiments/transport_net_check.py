"""Ablate future forecasts only, replay test indicators, compare with physical baselines."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import scipy
import transport_nets as nets
import transport_probe as base
from transport_audit import discrete_pd


class NoFuture(nets.Model):
    def value(self, models, k, x, s, mode, h=None):
        if k==base.N:
            return x.new_ones(len(x))
        return models[k](x, x.new_ones(1, base.N-k), self.heads[k][s])

    def table(self):
        """The original single-cup recursion, but the time-varying forecast is known."""
        a = torch.linspace(-1, 1, 101)
        self.grid_n = 101
        grid = torch.cartesian_prod(a, 2.5*a)
        for j in range(2):
            m, b = self.A[2*j:2*j+2, 2*j:2*j+2], self.B[2*j:2*j+2]
            kicks = base.NOISE[::2, :1]*self.C[j, 2*j:2*j+2]
            for k in reversed(range(base.N)):
                trans = {}
                for u in base.MOVES:
                    mid = grid @ m + u*b
                    y = (mid[:, None, :] + kicks*self.schedule[k]) @ m + u*b
                    ok = (mid[:, :1].abs() < 1) & (y[..., 0].abs() < 1)
                    trans[u] = y, ok
                for s, edges in self.layers[k].items():
                    values = []
                    for u, t in edges.items():
                        y, ok = trans[u]
                        val = 1. if k+1 == base.N else self.interp(
                            self.single[j, k+1, t].amax(1), y.flatten(0, 1)).reshape_as(ok)
                        values.append((ok.float()*val).mean(1))
                    self.single[j, k, s] = torch.stack(values, 1)*(grid[:, :1].abs()<1)


def paired(a, b):
    d = a.astype(float)-b.astype(float)
    mu = d.mean(1)
    m = 1.96*d.std(1, ddof=1)/(d.shape[1]**.5)
    return np.stack((mu, mu-m, mu+m), 1).tolist()


def main(argv):
    a = argparse.ArgumentParser()
    a.add_argument('--runs', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    args = a.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    log = dict(command=subprocess.list2cmdline(['python', *sys.argv]), python=platform.python_version(),
               torch=torch.__version__, scipy=scipy.__version__, numpy=np.__version__, threads=1,
               processor=platform.processor(), seeds=[113,227,331], test_seeds=[7030,8064],
               profiles=nets.SCHEDULES, n=2048, sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    paired_data = {}
    for task in ('beam', 'cups'):
        src = args.runs/f'20261213_transport_{task}_deeponet_v1'
        original = np.load(src/'paired.npz')
        meta = json.loads((src/'run.json').read_text())
        assert meta['sha256']['transport_nets.py']==hashlib.sha256(Path(nets.__file__).read_bytes()).hexdigest()
        p, blind = nets.Model(task), NoFuture(task)
        info = log[task] = {}
        data = [base.paths(p, 7030, 2048, 1), base.paths(p, 8064, 2048, 4)]
        values = {}
        for label, profile in nets.SCHEDULES.items():
            blind.schedule = torch.tensor(profile)
            samples = [(x, eps*blind.schedule[:, None, None, None]) for x, eps in data]
            if p.beam:
                z = np.stack([discrete_pd(p, pair, (2.,4.)) for pair in samples])
            else:
                blind.table()
                z = np.stack([base.simulate(blind, pair, 'single').numpy() for pair in samples])
            values[label] = {'baseline': z, 'full': [], 'current': []}
            paired_data[f'{task}_{label}_baseline'] = z.astype(np.uint8)
        for seed in log['seeds']:
            model, _ = nets.operator_fit(p, seed)
            for label, profile in nets.SCHEDULES.items():
                p.schedule = blind.schedule = torch.tensor(profile)
                samples = [(x, eps*p.schedule[:, None, None, None]) for x, eps in data]
                for name, env in [('full',p), ('current',blind)]:
                    out = np.stack([base.simulate(env, pair, 'bellman', model, 'deeponet').numpy()
                                    for pair in samples])
                    if name=='full' or label=='flat':
                        assert np.array_equal(out, original[f'{seed}_{label}_bellman'])
                    values[label][name].append(out)
                    paired_data[f'{task}_{seed}_{label}_{name}'] = out.astype(np.uint8)
        for label, item in values.items():
            f, c = [np.mean(item[k], 0, dtype=float) for k in ('full','current')]
            z = item['baseline']
            info[label] = dict(full=f.mean(1).tolist(), current=c.mean(1).tolist(),
                               baseline=z.mean(1).tolist(), future_effect=paired(f,c),
                               versus_baseline=paired(f,z))
            print(task, label, info[label], flush=True)
        log['elapsed_seconds'] = time.perf_counter()-start
        np.savez_compressed(args.out/'paired.npz', **paired_data)
        (args.out/'audit.json').write_text(json.dumps(log, indent=2), encoding='utf-8')
