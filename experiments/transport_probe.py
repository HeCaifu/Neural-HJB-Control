"""Small, explicitly discretized tests for the three-support beam and the two-cup tray."""
import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm
import torch
from torch import nn

# Coordinates are q/limit and qdot/(omega*limit) for each oscillator.
# One dimensionless control unit has equilibrium displacement gain[i].
N = 8
MOVES = (0, -1, 1)
NOISE = torch.tensor(list(itertools.product([-1., 1.], repeat=2)))
CFG = {
    "beam": dict(dt=.14, omega=[4., 7.], damping=[.08, .065], gain=[.62, 0.],
                 velocity_kick_std=[.295, .29], displacement_limit_m=.02),
    "cups": dict(dt=.10, omega=[12., 16.], damping=[.075, .09], gain=[-.65, -.65],
                 velocity_kick_std=[.19, .19], acceleration_unit=1.6,
                 max_velocity_units=3, distance_half_units=14)
}


def dyn(cfg, sub=1):
    """Exact affine drift over half of a subinterval, midpoint noise kick."""
    aa, bb, cc = torch.zeros(4, 4), torch.zeros(4), torch.zeros(2, 4)
    for j, (w, z, g, s) in enumerate(zip(cfg['omega'], cfg['damping'], cfg['gain'],
                                        cfg['velocity_kick_std'])):
        mat = np.array([[0, 1, 0], [-1, -2*z, g], [0, 0, 0.]])
        e = torch.tensor(expm(w*cfg['dt']/(2*sub)*mat), dtype=torch.float32)
        aa[2*j:2*j+2, 2*j:2*j+2] = e[:2, :2].T
        bb[2*j:2*j+2] = e[:2, 2]
        cc[j, 2*j+1] = s / sub**.5
    return aa, bb, cc


def route(beam):
    """Exact backward feasibility for a rest-to-rest stroke, d in half units of a*dt^2."""
    layers = [{(0, 0): {}}]
    for _ in range(N):
        nxt = {}
        for (d, v), edges in layers[-1].items():
            for a in MOVES:
                if beam or 0 <= v+a <= CFG["cups"]["max_velocity_units"]:
                    key = (0, 0) if beam else (d+2*v+a, v+a)
                    edges[a] = key
                    nxt[key] = {}
        layers.append(nxt)
    layers[-1] = {(0, 0) if beam else (CFG["cups"]["distance_half_units"], 0): {}}
    count = {s: 1 for s in layers[-1]}
    for k in range(N-1, -1, -1):
        layers[k] = {s: {a: t for a, t in es.items() if t in count}
                     for s, es in layers[k].items() if any(t in count for t in es.values())}
        count = {s: sum(count[t] for t in es.values()) for s, es in layers[k].items()}
    return layers, count[(0, 0)]


class Problem:
    def __init__(self, name):
        self.name, self.beam = name, name == 'beam'
        self.cfg = CFG[name]
        self.A, self.B, self.C = dyn(self.cfg)
        self.maps = {i: dyn(self.cfg, i) for i in (1, 4)}
        self.layers, self.routes = route(self.beam)
        self.single = {}

    def safe(self, x):
        mag = x[..., ::2].abs()
        if self.beam:
            return mag.sum(-1) < 1
        return mag.amax(-1) < 1

    def step(self, x, a, noise):
        mid = x @ self.A + a*self.B
        last = (mid + noise @ self.C) @ self.A + a*self.B
        return last, self.safe(mid) & self.safe(last)

    def odd_bound(self, k, x):
        """Enumerate all 2**(N-k) paths of the uncontrolled odd mode exactly."""
        m = self.A[2:, 2:]
        signs = NOISE[::2, :1] * self.C[1:, 2:]
        y = x[:, None, 2:]
        ok = torch.ones(len(x), 1, dtype=torch.bool)
        for _ in range(k, N):
            mid = y @ m
            ok = ok & (mid[..., 0].abs() < 1)
            y = (mid[:, :, None] + signs).reshape(len(x), -1, 2) @ m
            ok = ok.repeat_interleave(2, 1) & (y[..., 0].abs() < 1)
        return ok.float().mean(1)

    def features(self, x, s):
        if self.beam:
            # Each mode may be reversed independently for this symmetric objective.
            q, w = x[:, ::2], x[:, 1::2]
            return torch.cat((q*q, q*w, w*w), 1)
        d, v = s
        return torch.cat((x, x.square(), x.new_tensor([d/14, v/3]).expand(len(x), 2)), 1)

    def value(self, nets, k, x, s, mode, h=None):
        if k == N:
            return x.new_ones(len(x))
        pred = nets[k](self.features(x, s)).squeeze(-1)
        if mode in ('bound', 'clip'):
            h = self.odd_bound(k, x) if h is None else h
            return pred*h if mode == 'bound' else pred.minimum(h)
        return pred

    def actions(self, nets, k, x, s, mode, depth=1, exact=False):
        """First-action scores. Depth 2 optimizes one common second action before noise."""
        vals = []
        for a, t in self.layers[k][s].items():
            y, live = self.step(x[:, None, :], a, NOISE)
            if exact and k+1 < N:
                future = self.actions(None, k+1, y.flatten(0, 1), t, '', exact=True)
                val = future.amax(1).view_as(live)
            elif depth == 2 and k+1 < N:
                second = []
                for b, r in self.layers[k+1][t].items():
                    z, ok = self.step(y[:, :, None, :], b, NOISE)
                    val = 1. if nets is None else self.value(
                        nets, k+2, z.reshape(-1, 4), r, mode).reshape_as(ok)
                    second.append((val*(live[..., None] & ok).float()).mean((1, 2)))
                vals.append(torch.stack(second, 1).amax(1))
                continue
            else:
                val = 1. if nets is None else self.value(
                    nets, k+1, y.flatten(0, 1), t, mode).view_as(live)
            vals.append((val*live.float()).mean(1))
        return torch.stack(vals, 1)

    def samples(self, n, rng):
        x = 2*torch.rand((n, 4), generator=rng)-1
        x[:, 1::2] *= 1.25
        if self.beam:
            y, z = x[:, 0].clone(), x[:, 2].clone()
            x[:, 0], x[:, 2] = (y+z)/2, (y-z)/2
        return x

    def build_single(self):
        """Two 2D semi-Lagrangian single-cup solvers. Velocity clipping only for interpolation."""
        self.grid_n = 101
        a = torch.linspace(-1, 1, self.grid_n)
        grid = torch.cartesian_prod(a, 2.5*a)
        for j in range(2):
            m, b = self.A[2*j:2*j+2, 2*j:2*j+2], self.B[2*j:2*j+2]
            kicks = NOISE[::2, :1]*self.C[j, 2*j:2*j+2]
            trans = {}
            for u in MOVES:
                mid = grid @ m + u*b
                y = (mid[:, None, :] + kicks) @ m + u*b
                ok = (mid[:, :1].abs() < 1) & (y[..., 0].abs() < 1)
                trans[u] = y, ok
            for k in range(N-1, -1, -1):
                for s, edges in self.layers[k].items():
                    values = []
                    for u, t in edges.items():
                        y, ok = trans[u]
                        val = 1. if k+1 == N else self.interp(self.single[j, k+1, t].amax(1),
                                                             y.flatten(0, 1)).reshape_as(ok)
                        values.append((ok.float()*val).mean(1))
                    self.single[j, k, s] = torch.stack(values, 1)*(grid[:, :1].abs() < 1)

    def interp(self, table, x):
        n = self.grid_n
        p = (x/x.new_tensor([1., 2.5])+1).clamp(0, 2)*((n-1)/2)
        i = p.long().clamp(max=n-2)
        f = p-i
        idx = n*i[:, 0]+i[:, 1]
        a, b = f[:, 0], f[:, 1]
        if table.ndim == 2:
            a, b = a[:, None], b[:, None]
        return ((1-a)*((1-b)*table[idx]+b*table[idx+1])
                +a*((1-b)*table[idx+n]+b*table[idx+n+1]))

    def relaxed(self, k, x, s):
        left, right = [self.interp(self.single[j, k, s], x[:, 2*j:2*j+2]) for j in range(2)]
        prod = left*right
        gap = (left.amax(1)*right.amax(1)-prod.amax(1)).clamp(min=0.)
        return prod, gap


def fit(p, mode, seed):
    """Fitted value iteration. Matched candidates, initial weights and update budget."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+10000)
    order = torch.Generator().manual_seed(seed+20000)
    nets, log = {}, []
    start = time.perf_counter()
    for k in reversed(range(N)):
        batch, scores, hs, gap = [], [], [], []
        rows = (4096+len(p.layers[k])-1)//len(p.layers[k])
        with torch.no_grad():
            for s in p.layers[k]:
                pool = p.samples(3*rows, gen)
                x = pool[:rows]
                if mode == 'conflict':
                    g = p.relaxed(k, pool, s)[1]
                    gap.append(float((g>1e-6).float().mean()))
                    if g.sum() > 0:
                        weights = .5/len(g)+.5*g/g.sum()
                        ix = torch.multinomial(weights, rows, replacement=True, generator=order)
                        x = pool[ix]
                batch.append(p.features(x, s))
                scores.append(p.actions(nets, k, x, s, mode).amax(1))
                hs.append(p.odd_bound(k, x) if mode == 'bound' else torch.ones(len(x)))
        f, y, h = map(torch.cat, (batch, scores, hs))
        if mode == 'bound':
            assert (y <= h+1e-5).all()
        net = nn.Sequential(nn.Linear(f.shape[1], 48), nn.Tanh(), nn.Linear(48, 48),
                            nn.Tanh(), nn.Linear(48, 1), nn.Sigmoid())
        opt = torch.optim.Adam(net.parameters(), lr=.006)
        for _ in range(220):
            ids = torch.randint(len(y), (256,), generator=order)
            loss = ((net(f[ids]).flatten()*h[ids]-y[ids])**2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        nets[k] = net.eval().requires_grad_(False)
        log.append(dict(k=k, rows=len(y), sample_mse=float(((net(f).flatten()*h-y)**2).mean()),
                        conflict_fraction=np.mean(gap).item() if gap else None))
    return nets, dict(seconds=time.perf_counter()-start, layers=log)


def decide(p, k, x, s, name, nets, mode, gains=None):
    acts = x.new_tensor(list(p.layers[k][s]))
    if len(acts) == 1:
        return acts.expand(len(x))
    if name == 'pd':
        return (-(gains[0]*x[:, 0]+gains[1]*x[:, 1])).clamp(-1, 1)
    if name == 'gradient':
        with torch.enable_grad():
            xx = x.detach().requires_grad_()
            val = p.value(nets, k, xx, s, mode)
            return torch.autograd.grad(val.sum(), xx)[0][:, 1].sign()
    if name == 'single':
        q = p.relaxed(k, x, s)[0]
    else:
        q = p.actions(nets, k, x, s, mode, 1 if name == 'bellman' else 2)
    return acts[q.argmax(1)]


def paths(p, seed, n, sub):
    gen = torch.Generator().manual_seed(seed)
    x = p.samples(n, gen)*.42
    shape = (N, sub, n, 2)
    noise = (2*torch.randint(2, shape, generator=gen).float()-1 if sub == 1
             else torch.randn(shape, generator=gen))
    return x, noise


@torch.no_grad()
def simulate(p, data, name, nets=None, mode='', gains=None):
    x, noise = data
    n = len(x)
    A, B, C = p.maps[noise.shape[1]]
    live = torch.ones(n, dtype=torch.bool)
    d = torch.zeros(n, dtype=torch.long)
    v = d.clone()
    for k in range(N):
        a = torch.zeros(n)
        for s in p.layers[k]:
            ids = torch.where(live & (d==s[0]) & (v==s[1]))[0]
            if len(ids):
                a[ids] = decide(p, k, x[ids], s, name, nets, mode, gains)
        if not p.beam:
            d += 2*v + a.long()
            v += a.long()
        for z in noise[k]:
            mid = x @ A + a[:, None]*B
            x = (mid+z @ C) @ A + a[:, None]*B
            live &= p.safe(mid) & p.safe(x)
    if not p.beam:
        assert ((d[live]==p.cfg['distance_half_units']) & (v[live]==0)).all()
    return live.float()


@torch.no_grad()
def reference(p):
    # Complete four-step stochastic feedback tree at independently chosen interior states.
    k = N-4
    rng = torch.Generator().manual_seed(9491)
    cases = []
    for s, edges in p.layers[k].items():
        if len(edges) < 2:
            continue
        x = p.samples(128 if p.beam else 40, rng)
        q = p.actions(None, k, x, s, '', exact=True)
        cases.append((s, x, q))
        if p.beam:
            assert (q.amax(1)<=p.odd_bound(k, x)).all()
    return cases


@torch.no_grad()
def check(p, cases, nets, mode):
    k = N-4
    report = []
    for s, x, q in cases:
        best = q.amax(1)
        pred = p.value(nets, k, x, s, mode)
        scores = p.actions(nets, k, x, s, mode)
        regret = best-q.gather(1, scores.argmax(1)[:, None]).squeeze(1)
        excess = (pred>p.odd_bound(k, x)+1e-6).float() if p.beam else torch.zeros_like(pred)
        report.append(torch.stack([(pred-best).abs(), regret, (regret>0).float(), excess], 1))
    values = torch.cat(report)
    return dict(n=len(values), mae=values[:, 0].mean().item(), regret=values[:, 1].mean().item(),
                suboptimal=values[:, 2].mean().item(),
                above_bound=values[:, 3].mean().item() if p.beam else None)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=CFG)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[113, 227, 331])
    parser.add_argument('--n', type=int, default=2048)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    p = Problem(args.task)
    result = dict(task=args.task, config=p.cfg, steps=N, open_loop_sequences=p.routes,
                  threads=torch.get_num_threads(), python=platform.python_version(),
                  torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                  processor=platform.processor(), system=platform.platform(),
                  command=subprocess.list2cmdline(['python', *sys.argv]),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  seeds=args.seeds, n=args.n, reference_seed=9491, plan_seed=7030,
                  validation_seed=6110, fine_seed=8064, fit={}, reference={}, rates={},
                  comparisons={})
    if not p.beam:
        t = time.perf_counter()
        p.build_single()
        result['single_table_seconds'] = time.perf_counter()-t
    cases = reference(p)
    data = [paths(p, 7030, args.n, 1), paths(p, 8064, args.n, 4)]
    records = {}

    def run(key, *params):
        y = torch.stack([simulate(p, d, *params) for d in data])
        records[key] = y
        result['rates'][key] = y.mean(1).tolist()
        print(key, result['rates'][key], flush=True)

    def compare(key, base):
        diff = records[key]-records[base]
        mean = diff.mean(1)
        margin = 1.96*diff.std(1)/args.n**.5
        result['comparisons'][key+' minus '+base] = torch.stack(
            (mean, mean-margin, mean+margin), 1).tolist()

    if p.beam:
        d = paths(p, 6110, 2048, 1)
        gains = list(itertools.product((0., .5, 1., 2., 4.), (.5, 1., 2., 4., 8.)))
        winner = max(gains, key=lambda g: simulate(p, d, 'pd', gains=g).sum().item())
        result['pd_gains'] = list(winner)
        run('PD', 'pd', None, '', winner)
        result['odd_only_ceiling_mean_train_law'] = float(p.odd_bound(0, data[0][0]).mean())
    else:
        run('single_product', 'single')
    run('MPC2', 'mpc')
    for seed in args.seeds:
        for m in ['plain', 'bound' if p.beam else 'conflict']:
            nets, metrics = fit(p, m, seed)
            tag = str(seed)+'_'+m
            result['fit'][tag] = metrics
            for mode in ([m, 'clip'] if m=='plain' and p.beam else [m]):
                key = str(seed)+'_'+mode
                result['reference'][key] = check(p, cases, nets, mode)
                run(key, 'bellman', nets, mode)
                if mode != 'plain':
                    compare(key, str(seed)+'_plain')
                if mode != 'clip':
                    run(key+'_MPC2', 'hybrid', nets, mode)
                    compare(key+'_MPC2', 'MPC2')
                    compare(key+'_MPC2', key)
                    if p.beam:
                        run(key+'_grad', 'gradient', nets, mode)
                        compare(key+'_grad', 'PD')
                        compare(key, 'PD')
                    else:
                        compare(key, 'single_product')
        result['elapsed_s'] = time.perf_counter()-start
        (args.out/'run.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        np.savez_compressed(args.out/'paired.npz', **{k:y.numpy().astype('uint8') for k,y in records.items()})
    print('seconds', result['elapsed_s'])
