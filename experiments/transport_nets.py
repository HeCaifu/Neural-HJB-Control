"""CPU pilot for kinetic PINNs and a forecast-to-value DeepONet. No policy labels."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from torch import nn
import transport_probe as base

N = base.N
SCHEDULES = {
    'flat': [1.]*8,
    'front': [1.45, 1.4, 1.25, 1.15, .85, .75, .60, .55],
    'back': [.55, .60, .75, .85, 1.15, 1.25, 1.40, 1.45],
    'pulse': [.60, .65, .60, 1.4, 1.4, .65, .60, .60],
}


class Model(base.Problem):
    def __init__(self, task):
        super().__init__(task)
        self.schedule = torch.ones(N)
        self.heads = [{s: i for i, s in enumerate(layer)} for layer in self.layers]

    def actions(self, nets, k, x, s, mode, depth=1, exact=False):
        # Allow time-dependent noise in the exact tree and in two-step open-loop MPC.
        vals = []
        for a, t in self.layers[k][s].items():
            y, ok = self.step(x[:, None], a, base.NOISE*self.schedule[k])
            if exact and k+1 < N:
                v = self.actions(None, k+1, y.flatten(0, 1), t, '', exact=True)
                val = v.amax(1).view_as(ok)
            elif depth == 2 and k+1 < N:
                q2 = []
                for b, r in self.layers[k+1][t].items():
                    z, safe = self.step(y[:, :, None], b, base.NOISE*self.schedule[k+1])
                    v = self.value(nets, k+2, z.reshape(-1, 4), r, mode)
                    q2.append((v.reshape_as(safe)*(ok[:, :, None] & safe)).mean((1, 2)))
                vals.append(torch.stack(q2, 1).amax(1))
                continue
            elif k+1 == N:
                val = torch.ones_like(ok, dtype=x.dtype)
            else:
                val = self.value(nets, k+1, y.flatten(0, 1), t, mode).view_as(ok)
            vals.append((val*ok).mean(1))
        return torch.stack(vals, 1)

    def value(self, nets, k, x, s, mode, h=None):
        if k == N:
            return x.new_ones(len(x))
        if mode == 'pin':
            if self.beam:
                return nets[0](x, x.new_full((len(x), 1), (N-k)/N)).flatten()
            q = nets[k](x, x.new_ones(len(x), 1))
            return q[:, nets[k].edges[s]].amax(1)
        return nets[k](x, self.schedule[None, k:], self.heads[k][s])

    def features(self, x, s):
        return super().features(x, s)


def normalized(x, beam):
    if beam:
        q, v = x[:, ::2], x[:, 1::2]
        return torch.cat((q*q, q*v, v*v), dim=1)
    return torch.cat((x, x*x), dim=1)


class PINN(nn.Module):
    """Beam: full continuous HJB. Cups: one head per admissible fixed-action edge."""
    def __init__(self, p, k):
        super().__init__()
        self.beam = p.beam
        self.edges, self.pairs = {}, []
        for s, es in p.layers[k].items():
            self.edges[s] = list(range(len(self.pairs), len(self.pairs)+len(es)))
            self.pairs.extend(es.items())
        self.net = nn.Sequential(nn.Linear(7 if p.beam else 9, 64), nn.Tanh(),
                                 nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh(),
                                 nn.Linear(48, 1 if p.beam else len(self.pairs)), nn.Sigmoid())

    def forward(self, x, tau):
        return self.net(torch.cat((normalized(x, self.beam), tau), 1))


def boundary(p, n, gen):
    # At a kinetic boundary only prescribe the outgoing trace.
    x = p.samples(n, gen)
    i = torch.arange(n)
    side = torch.randint(2, (n,), generator=gen)
    sign = torch.randint(2, (n,), generator=gen).float()*2-1
    q, v = x[:, ::2], x[:, 1::2]
    if p.beam:
        # Convert to independent mirror displacements, then back.
        r = torch.stack((q[:, 0]+q[:, 1], q[:, 0]-q[:, 1]), 1)
        r[i, side] = sign
        q[:, 0] = (r[:, 0]+r[:, 1])/2
        q[:, 1] = (r[:, 0]-r[:, 1])/2
        direction = v[:, 0]*p.cfg['omega'][0]+(1-2*side)*v[:, 1]*p.cfg['omega'][1]
    else:
        q[i, side] = sign
        direction = v[i, side]
    v.mul_(torch.where(direction*sign < 0, -1., 1.)[:, None])
    return x


def grad(y, x):
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]


def residual(p, model, x, tau, ids):
    # tau is time remaining divided by the horizon (or by one control period).
    x.requires_grad_(True)
    tau.requires_grad_(True)
    val = model(x, tau).gather(1, ids[:, None]).flatten()
    g = grad(val, x)
    vv = torch.stack([grad(g[:, j], x)[:, j] for j in (1, 3)], 1)
    cfg = p.cfg
    w, z, gain, kick = [x.new_tensor(cfg[key]) for key in
                        ['omega', 'damping', 'gain', 'velocity_kick_std']]
    q, v = x[:, ::2], x[:, 1::2]
    drift = (w*(v*g[:, ::2] - (q+2*z*v)*g[:, 1::2])).sum(1)
    diff = (.5*kick.square()*vv).sum(1)/cfg['dt']
    coef = (w*gain*g[:, 1::2]).sum(1)
    control = coef.abs() if p.beam else coef*x.new_tensor([a for a, _ in model.pairs])[ids]
    return -grad(val, tau).flatten()/(N if p.beam else 1) + cfg['dt']*(drift+diff+control)


def pinn_fit(p, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10000+seed)
    nets, log = {}, []
    for k in ([0] if p.beam else reversed(range(N))):
        model = PINN(p, k)
        count, batch = (2000, 192) if p.beam else (480, 192)
        opt = torch.optim.Adam(model.parameters(), lr=.003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, count, eta_min=.0002)
        for it in range(count+1):
            ids = torch.randint(1 if p.beam else len(model.pairs), (batch,), generator=gen)
            tau = torch.rand((batch, 1), generator=gen)
            x = p.samples(batch, gen)
            err = residual(p, model, x, tau, ids).square().mean()
            xb = boundary(p, batch, gen)
            b = model(xb, torch.rand((batch, 1), generator=gen)).square().mean()
            xe = p.samples(batch, gen)
            with torch.no_grad():
                if p.beam or k+1 == N:
                    target = 1.
                else:
                    v = nets[k+1](xe, torch.ones(batch, 1))
                    target = torch.stack([v[:, nets[k+1].edges[s]].amax(1)
                                          for _, s in model.pairs], 1)
            term = (model(xe, torch.zeros(batch, 1))-target).square().mean()
            loss = err + .5*b + term
            if it == count:
                log.append(dict(layer=k, updates=count, pde_mse=err.item(),
                                exit_mse=b.item(), terminal_mse=term.item()))
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        nets[k] = model.eval().requires_grad_(False)
    return nets, log


class DeepONet(nn.Module):
    """Branch sensors: remaining noise standard deviations, not future noise realizations."""
    def __init__(self, p, k):
        super().__init__()
        self.beam = p.beam
        self.width = 32
        self.branch = nn.Sequential(nn.Linear(N-k, 48), nn.Tanh(), nn.Linear(48, self.width))
        self.trunk = nn.Sequential(nn.Linear(6 if p.beam else 8, 64), nn.Tanh(),
                                   nn.Linear(64, 64), nn.Tanh(),
                                   nn.Linear(64, self.width*len(p.layers[k])))
        self.bias = nn.Parameter(torch.zeros(len(p.layers[k])))

    def forward(self, x, signal, head):
        trunk = self.trunk(normalized(x, self.beam)).view(len(x), -1, self.width)
        branch = self.branch((signal-1.)*2)
        return ((trunk[torch.arange(len(x)), head]*branch).sum(1)+self.bias[head]).sigmoid()


def operator_fit(p, seed, fixed=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed+10000)
    sampling = torch.Generator().manual_seed(seed+20000)
    nets, log = {}, []
    for k in reversed(range(N)):
        rows = (8192+len(p.layers[k])-1)//len(p.layers[k])
        states, forecasts, heads, targets = [], [], [], []
        with torch.no_grad():
            for s, edges in p.layers[k].items():
                x = p.samples(rows, gen)
                # iid sensor values, half of them mixed with a common random offset.
                signal = torch.rand((rows, N-k), generator=gen)
                signal[::2] = .4*signal[::2]+.6*torch.rand((len(signal[::2]), 1), generator=gen)
                signal = .5+signal
                if fixed:
                    signal.fill_(1.)
                vals = []
                for a, t in edges.items():
                    y, ok = p.step(x[:, None], a, base.NOISE*signal[:, :1, None])
                    if k+1 == N:
                        z = 1.
                    else:
                        z = nets[k+1](y.flatten(0, 1), signal[:, 1:].repeat_interleave(4, 0),
                                       p.heads[k+1][t]).reshape_as(ok)
                    vals.append((z*ok.float()).mean(1))
                states.append(x)
                forecasts.append(signal)
                heads.append(torch.full((rows,), p.heads[k][s], dtype=torch.long))
                targets.append(torch.stack(vals, 1).amax(1))
        x, f, h, y = [torch.cat(a) for a in (states, forecasts, heads, targets)]
        net = DeepONet(p, k)
        opt = torch.optim.Adam(net.parameters(), lr=.004)
        for _ in range(400):
            ids = torch.randint(len(y), (256,), generator=sampling)
            loss = (net(x[ids], f[ids], h[ids])-y[ids]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        nets[k] = net.eval().requires_grad_(False)
        log.append(dict(layer=k, rows=len(y), updates=400,
                        training_mse=(net(x, f, h)-y).square().mean().item()))
    return nets, log


def main(argv):
    a = argparse.ArgumentParser()
    a.add_argument('task', choices=['beam', 'cups'])
    a.add_argument('method', choices=['pin', 'deeponet', 'fixed'])
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--seeds', type=int, nargs='+', default=[113, 227, 331])
    args = a.parse_args(argv)
    torch.set_num_threads(1)
    start = time.perf_counter()
    p = Model(args.task)
    schedules = SCHEDULES if args.method == 'deeponet' else {'flat': SCHEDULES['flat']}
    init = [base.paths(p, 7030, 2048, 1), base.paths(p, 8064, 2048, 4)]
    meta = dict(cpu=platform.processor(), os=platform.platform(), numpy=np.__version__,
                torch=torch.__version__, scipy=scipy.__version__, python=platform.python_version(),
                sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                         for f in [Path(__file__), Path(base.__file__)]},
                command=subprocess.list2cmdline(['python', *sys.argv]),
                task=args.task, method=args.method, cfg=p.cfg, threads=1, n=2048, test_seeds=[7030,8064],
                schedules=schedules, reference_seed=9491, seeds=args.seeds, runs={})
    args.out.mkdir(parents=True, exist_ok=False)
    cases = {}
    for label, profile in schedules.items():
        p.schedule = torch.tensor(profile)
        # The base reference includes a constant-noise upper bound specific to flat.
        if label == 'flat':
            cases[label] = base.reference(p)
        else:
            cases[label] = [(s, x, p.actions(None, N-4, x, s, '', exact=True))
                            for s, x, _ in cases['flat']]
    raw = {}
    for seed in args.seeds:
        begin = time.perf_counter()
        nets, log = (pinn_fit(p, seed) if args.method=='pin'
                     else operator_fit(p, seed, args.method=='fixed'))
        report = meta['runs'][seed] = dict(fit_seconds=time.perf_counter()-begin, log=log,
            parameters=sum(w.numel() for m in nets.values() for w in m.parameters()), tests={})
        for label, profile in schedules.items():
            data = [(x, noise*torch.tensor(profile)[:,None,None,None]) for x, noise in init]
            for blind in ([False, True] if label!='flat' else [False]):
                p.schedule = torch.ones(N) if blind else torch.tensor(profile)
                tag = label+('_blind' if blind else '')
                ref = base.check(p, cases[label], nets, args.method)
                if label!='flat':
                    ref.pop('above_bound')
                r = report['tests'][tag] = dict(ref=ref)
                controls = ['bellman']
                if label=='flat':
                    controls.append('hybrid')
                    if p.beam:
                        controls.append('gradient')
                for ctrl in controls:
                    y = torch.stack([base.simulate(p, sample, ctrl, nets, args.method) for sample in data])
                    raw[f'{seed}_{tag}_{ctrl}'] = y.numpy().astype(np.uint8)
                    r[ctrl] = y.mean(1).tolist()
                if label == 'flat':
                    print(seed, 'fitted', round(report['fit_seconds'], 2), r, flush=True)
        meta['elapsed_seconds'] = time.perf_counter()-start
        (args.out/'run.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        np.savez_compressed(args.out/'paired.npz', **raw)
    print('seconds', meta['elapsed_seconds'])
