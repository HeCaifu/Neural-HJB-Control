"""第一阶段高维受限随机 HJB 实验。入口：compare.py --hjb-advantage。"""
import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

if __package__:
    from .hjb_advantage_grid import Grid4D, LIMITS
    from .hjb_advantage_model import (ALPHA, CAP, OBS_WEIGHT, RADIUS, SIGMA, T, Chain,
                                      Network, gradient_action, value_gradient)
else:
    from hjb_advantage_grid import Grid4D, LIMITS
    from hjb_advantage_model import (ALPHA, CAP, OBS_WEIGHT, RADIUS, SIGMA, T, Chain,
                                     Network, gradient_action, value_gradient)

DIMS = [4, 8, 16, 32, 64]
SEEDS = [113, 227, 331]
LQR, APF, GRID = "Clipped_LQR", "Tuned_APF_LQR", "Grid_HJB_4D"
MP16, MP128 = "Online_MPPI_16", "Online_MPPI_128"
DIRECT, PINN = "Direct_Policy", "Naive_PINN_Grad"
GRAD, ONE = "Neural_HJB_Grad", "Neural_HJB_1Step"


@dataclass(frozen=True)
class Config:
    updates: int = 600
    batch: int = 96
    train_steps: int = 40
    bellman: int = 5
    adjoint: int = 7
    eval_steps: int = 80
    paths: int = 256
    validation: int = 256
    nodes: int = 29
    grid_steps: int = 120
    horizon: int = 16
    dual_paths: int = 128
    dual_updates: int = 64
    warmup: int = 6
    single_repeats: int = 61
    batch_repeats: int = 11
    smoke: bool = False


SMOKE = Config(updates=2, batch=4, train_steps=4, bellman=2, adjoint=2, eval_steps=4,
               paths=4, validation=4, nodes=7, grid_steps=8, horizon=2, dual_paths=2,
               dual_updates=2, warmup=1, single_repeats=4, batch_repeats=1, smoke=True)


def generator(chain, seed):
    return torch.Generator(device=chain.K.device).manual_seed(seed)


def normal(x, shape, rng):
    return torch.randn(shape, device=x.device, dtype=x.dtype, generator=rng)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def noise(chain, x, h, rng, scale=1.):
    return (SIGMA * scale * math.sqrt(h)) * normal(x, (len(x), chain.p), rng)


def fixed_paths(chain, count, steps, seed, ood=False):
    # 在 CPU 生成真实扰动，同一维度的 CPU/GPU、方法和训练种子共享路径编号。
    rng = torch.Generator().manual_seed(seed)
    cpu = chain if chain.K.device.type == "cpu" else copy.copy(chain)
    if cpu is not chain:
        cpu._buffers = {**chain._buffers, "K": chain.K.cpu()}
    x = cpu.initial(count, rng, ood)
    kicks = torch.randn(steps, count, chain.p, generator=rng)
    kicks *= (1.35 if ood else 1.) * SIGMA * math.sqrt(T / steps)
    return x.to(chain.K.device), kicks.to(chain.K.device)


def direct_loss(net, c, cfg, rng):
    x = c.initial(cfg.batch, rng)
    total = x.new_zeros(len(x))
    h = T / cfg.train_steps
    for k in range(cfg.train_steps):
        u = net(c, (cfg.train_steps - k) * h, x)
        total = total + h * c.running(x, u)
        x = c.step(x, u, h, noise(c, x, h, rng))
    return (total + c.terminal(x)).mean()


def pinn_loss(net, c, cfg, rng):
    uniform = torch.rand(cfg.batch, c.d + 1, generator=rng, device=c.K.device)
    q, v = uniform[:, :c.p], uniform[:, c.p:c.d]
    x = torch.cat((2.8 * q - 1.4, 4 * v - 2), 1).requires_grad_()
    tau = (T * uniform[:, -1:]).requires_grad_()
    val = net(c, tau, x)
    gx, vt = torch.autograd.grad(val.sum(), (x, tau), create_graph=True)
    trace = x.new_zeros(len(x))
    for i in range(c.p, c.d):
        trace = trace + torch.autograd.grad(gx[:, i].sum(), x, create_graph=True)[0][:, i]
    q, v = x.split(c.p, 1)
    u = c.feedback(gx).detach()  # 包络导数，含盒约束
    drift = torch.cat((v, c.accel(q, v, u @ c.bv.T)), 1)
    residual = vt.flatten() - (gx * drift).sum(1) - 0.5 * SIGMA**2 * trace - c.running(x, u)
    return residual.square().mean()


def stochastic_loss(net, target, c, cfg, rng, times_rng, frac):
    h = T / cfg.train_steps
    k = int(times_rng.integers(cfg.train_steps))
    tau = (cfg.train_steps - k) * h
    amp = 0.85 * (1 - frac)

    def explore(t, state):
        u = gradient_action(net, c, t, state)
        return (u + amp * normal(u, u.shape, rng)).clamp(-CAP, CAP)

    with torch.no_grad():
        x = c.initial(cfg.batch, rng, explore=True)
        for j in range(k):
            u = explore((cfg.train_steps - j) * h, x)
            x = c.step(x, u, h, noise(c, x, h, rng))
        state = x
        y = x.new_zeros(len(x))
        m = min(cfg.bellman, cfg.train_steps - k)
        for j in range(m):
            t = tau - j * h
            u = explore(t, state)
            grad = value_gradient(target, c, t, state)
            kick = noise(c, state, h, rng)
            y += h * c.running(state, u) - (grad[:, c.p:] * kick).sum(1)
            state = c.step(state, u, h, kick)
        y += target(c, max(0., tau - m * h), state)

    # 独立噪声的冻结动作路径导数，终点值对状态的导数必须保留。
    leaf = x.detach().requires_grad_(True)
    state = leaf
    path = leaf.new_zeros(len(leaf))
    m = min(cfg.adjoint, cfg.train_steps - k)
    for j in range(m):
        u = gradient_action(net, c, tau - j * h, state)
        path = path + h * c.running(state, u)
        state = c.step(state, u, h, noise(c, state, h, rng))
    path = path + target(c, max(0., tau - m * h), state)
    costate = torch.autograd.grad(path.sum(), leaf)[0].detach()
    # 两次独立前向。一阶预测的参数梯度需要混合导数，不组装空间 Hessian。
    pred = net(c, tau, x)
    pred_grad = value_gradient(net, c, tau, x, create_graph=True)
    return (pred - y).square().mean() + (0.5 * c.n)**2 * (pred_grad - costate).square().mean()


def train(method, c, cfg, seed):
    torch.manual_seed(seed)
    rng = generator(c, 100_000 + seed)
    width = 16 if cfg.smoke else min(256, max(128, 3 * c.d))
    sync(c.K.device)
    start = time.perf_counter()
    net = Network(c, width, direct=method == DIRECT).to(c.K.device)
    target = copy.deepcopy(net).requires_grad_(False) if method == GRAD else None
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.updates, eta_min=5e-5)
    times_rng = np.random.default_rng(200_000 + seed)
    log = []
    sync(c.K.device)
    loop_start = time.perf_counter()
    for i in range(cfg.updates):
        opt.zero_grad(set_to_none=True)
        if method == DIRECT:
            loss = direct_loss(net, c, cfg, rng)
        elif method == PINN:
            loss = pinn_loss(net, c, cfg, rng)
        else:
            loss = stochastic_loss(net, target, c, cfg, rng, times_rng, i / max(1, cfg.updates - 1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10., error_if_nonfinite=True)
        opt.step()
        sched.step()
        if target is not None:
            with torch.no_grad():
                for p, new in zip(target.parameters(), net.parameters()):
                    p.lerp_(new, 0.025)
        if i % max(1, cfg.updates // 10) == 0 or i == cfg.updates - 1:
            log.append([i + 1, loss.item()])
    sync(c.K.device)
    end = time.perf_counter()
    return net.eval().requires_grad_(False), dict(train_s=end - start, updates=cfg.updates,
        update_ms=1000 * (end - loop_start) / cfg.updates, loss=log, width=width,
        parameters=sum(p.numel() for p in net.parameters()))


@torch.no_grad()
def mppi(c, tau, x, rng, samples, h, horizon, rep, look):
    steps = min(horizon, max(1, round(tau / h)))
    nominal = x
    particles = x.repeat_interleave(samples, dim=0)
    score = particles.new_zeros(len(particles))
    for j in range(steps):
        t = tau - j * h
        base = c.classical(t, nominal, rep, look)
        nominal = c.step(nominal, base, h, 0.)
        u = (base.repeat_interleave(samples, dim=0)
             + 1.15 * normal(x, (len(particles), c.m), rng)).clamp(-CAP, CAP)
        if j == 0:
            first = u.reshape(len(x), samples, c.m)
        score += h * c.running(particles, u)
        particles = c.step(particles, u, h, noise(c, particles, h, rng))
    score = (score + c.prior(max(0., tau - steps * h), particles)).reshape(len(x), samples)
    weights = torch.softmax(-(score - score.amin(1, keepdim=True)) / 0.5, dim=1)
    return (weights.unsqueeze(-1) * first).sum(1).clamp(-CAP, CAP)


def one_step(c, net, tau, x, rng, h):
    h = min(h, tau)
    u = gradient_action(net, c, tau, x)
    # 每个状态抽一条 Rademacher 方向，正负点共用三次迭代；期望协方差正确。
    direction = torch.randint(2, (len(x), c.p), generator=rng, device=x.device)
    kick = SIGMA * math.sqrt(h) * (2 * direction - 1).to(x.dtype)

    def score(action):
        plus = c.step(x, action, h, kick)
        minus = c.step(x, action, h, -kick)
        return h * c.running(x, action) + 0.5 * (
            net(c, tau - h, plus) + net(c, tau - h, minus))

    for _ in range(3):
        with torch.enable_grad():
            u = u.detach().requires_grad_()
            old = score(u)
            g = torch.autograd.grad(old.sum(), u)[0]
        with torch.no_grad():
            new = (u - 0.75 * g / (h * c.r)).clamp(-CAP, CAP)
            u = torch.where((score(new) <= old).unsqueeze(1), new, u).detach()
    return u


class Controller:
    def __init__(self, name, chain, cfg, *, rep=0., look=0., grid=None, net=None):
        self.name, self.c, self.cfg = name, chain, cfg
        self.rep, self.look, self.grid, self.net = rep, look, grid, net

    @torch.no_grad()
    def __call__(self, tau, x, rng):
        h = T / self.cfg.eval_steps
        if self.name in (LQR, APF):
            return self.c.classical(tau, x, self.rep, self.look)
        if self.name == GRID:
            return self.grid.action(tau, x)
        if self.name in (MP16, MP128):
            return mppi(self.c, tau, x, rng, 16 if self.name == MP16 else 128, h,
                        self.cfg.horizon, self.rep, self.look)
        if self.name == DIRECT:
            return self.net(self.c, tau, x)
        if self.name == ONE:
            return one_step(self.c, self.net, tau, x, rng, h)
        return gradient_action(self.net, self.c, tau, x)

    def cpu(self):
        if self.c.K.device.type == "cpu":
            return self
        return Controller(self.name, copy.deepcopy(self.c).cpu(), self.cfg, rep=self.rep,
                          look=self.look, net=copy.deepcopy(self.net).cpu() if self.net else None,
                          grid=Grid4D_cpu(self.grid) if self.grid else None)


def Grid4D_cpu(grid):
    # 仅复制缓冲区至 CPU，避免在显存中临时复制整套时间层。
    cpu = copy.copy(grid)
    cpu._buffers = {k: v.cpu() for k, v in grid.named_buffers()}
    return cpu


@torch.no_grad()
def rollout(ctrl, paths, seed, *, collect=False):
    x, kicks = paths
    steps = len(kicks)
    h = T / steps
    rng = generator(ctrl.c, seed)
    cost = x.new_zeros(len(x))
    hit = ctrl.c.intrusion(x)
    checkpoints = []
    outside = x.new_zeros(len(x))
    limits = x.new_tensor(LIMITS) if ctrl.name == GRID else None
    for j in range(steps):
        tau = (steps - j) * h
        if limits is not None:
            outside += ((x < limits[:, 0]) | (x > limits[:, 1])).any(1)
        if collect and j in {i * steps // 5 for i in range(5)}:
            checkpoints.append((tau, x))
        u = ctrl(tau, x, rng)
        cost += h * ctrl.c.running(x, u)
        x = ctrl.c.step(x, u, h, kicks[j])
        hit |= ctrl.c.intrusion(x)
    return cost + ctrl.c.terminal(x), hit, checkpoints, outside.mean() / steps


def tune_apf(c, cfg, paths):
    scores = []
    for rep in ([0., 0.12] if cfg.smoke else [0., 0.025, 0.08, 0.24, 0.72]):
        for look in ([0.2] if cfg.smoke or rep == 0 else [0., 0.15, 0.35, 0.55]):
            ctrl = Controller(APF, c, cfg, rep=rep, look=look)
            costs, *_ = rollout(ctrl, paths, 0)
            scores.append(dict(rep=rep, look=look, cost=costs.mean().item()))
    return min(scores, key=lambda s: s["cost"]), scores


@torch.no_grad()
def reachable_cost_bound(c, x, kicks):
    """逐路径对零惩罚信息松弛给出可计算下界。区间传播服从相同的离散 RK2。"""
    h = T / len(kicks)
    q, v = x.double().split(c.p, 1)
    rq, rv = torch.zeros_like(q), torch.zeros_like(v)
    K, damp, center = c.K.double(), c.c.double(), c.center.double()
    thrust_rad = CAP * c.bv.double().sum(1)
    valid = torch.ones(len(x), device=x.device, dtype=torch.bool)

    def accel(q, rq, v, rv):
        low, high = (q - rq).pow(3), (q + rq).pow(3)
        mid = -q @ K.T - ALPHA * (low + high)/2 - damp*v
        rad = rq @ K.abs().T + ALPHA * (high - low)/2 + damp*rv + thrust_rad
        return mid, rad

    def bound(terminal):
        q2 = (q.abs() - rq).clamp_min(0).square().sum(1)
        v2 = (v.abs() - rv).clamp_min(0).square().sum(1)
        far = (q.reshape(-1, c.n, 2) - center).abs() + rq.reshape(-1, c.n, 2)
        obs = OBS_WEIGHT * (-0.5 * far.square().sum(2) / RADIUS**2).exp().mean(1)
        if terminal:
            return (6*q2 + 1.5*v2)/(2*c.n) + 0.5*obs
        return (1.2*q2 + 0.25*v2)/(2*c.n) + obs

    result = q.new_zeros(len(x))
    for kick in kicks:
        result += h * bound(False) * valid
        a, ra = accel(q, rq, v, rv)
        vm, rvm = v + h*a/2, rv + h*ra/2
        am, ram = accel(q + h*v/2, rq + h*rv/2, vm, rvm)
        q, v = q + h*vm, v + h*am + kick.double()
        rq, rv = rq + h*rvm, rv + h*ram
        rq += 1e-12 * (1 + q.abs() + rq)
        rv += 1e-12 * (1 + v.abs() + rv)
        valid &= ((q.abs() + rq < 100) & (v.abs() + rv < 100)).all(1)
        # 包含区间过宽后，其余非负代价用零下界，避免区间运算溢出。
        q, rq, v, rv = [torch.where(valid[:, None], z, 0.) for z in (q, rq, v, rv)]
    return result + valid * bound(True)


def dual_search(net, c, cfg, paths):
    x0, kicks = paths
    x0, kicks = x0[:cfg.dual_paths], kicks[:, :cfg.dual_paths]
    h = T / len(kicks)
    chunks = []
    for i in range(0, len(x0), 32):
        start_x, dw = x0[i:i+32], kicks[:, i:i+32]
        x = start_x
        init = []
        with torch.no_grad():
            for j, kick in enumerate(dw):
                u = gradient_action(net, c, (len(dw) - j) * h, x)
                init.append(u)
                x = c.step(x, u, h, kick)
        controls = torch.stack(init).detach().requires_grad_()
        opt = torch.optim.Adam([controls], lr=0.08)
        best = x.new_full((len(x),), math.inf)
        for k in range(cfg.dual_updates + 1):
            x = start_x
            total = x.new_zeros(len(x))
            for j, (u, kick) in enumerate(zip(controls, dw)):
                # 系数取在左端，重新沿当前候选序列求值。混合导数使惩罚能传回先前动作。
                grad = value_gradient(net, c, (len(dw) - j) * h, x, create_graph=k < cfg.dual_updates)
                total = total + h*c.running(x, u) - (grad[:, c.p:] * kick).sum(1)
                x = c.step(x, u, h, kick)
            obj = total + c.terminal(x)
            if k == 0:
                initial = obj.detach()
            best = torch.minimum(best, obj.detach())
            if k < cfg.dual_updates:
                opt.zero_grad(set_to_none=True)
                obj.sum().backward()
                opt.step()
                with torch.no_grad():
                    controls.clamp_(-CAP, CAP)
        chunks.append(torch.stack((initial, best), 1).cpu())
    scores = torch.cat(chunks).double().numpy()
    lower = reachable_cost_bound(c, x0, kicks).cpu().numpy()
    return dict(local_objective=scores[:, 1].tolist(), warm_start_objective=scores[:, 0].tolist(),
                local_mean=float(scores[:, 1].mean()), local_se=float(scores[:, 1].std(ddof=1)/math.sqrt(len(x0))),
                certified_path_lower=lower.tolist(), lower_mean=float(lower.mean()),
                lower_se=float(lower.std(ddof=1)/math.sqrt(len(x0))))


def bench(ctrl, batch, warmup, repeats):
    c = ctrl.c
    rng = generator(c, 710007)
    x = c.initial(batch, rng)
    # 固定中期状态，使用完整预测窗；不把生成真实测试集或设备拷贝计入查询。
    for _ in range(warmup):
        ctrl(T/2, x, rng)
    sync(x.device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        ctrl(T/2, x, rng)
        sync(x.device)
        samples.append((time.perf_counter_ns() - start) / 1000)
    return dict(p50_us=float(np.median(samples)), p95_us=float(np.percentile(samples, 95)),
                samples_us=samples)


def timings(ctrl):
    cfg = ctrl.cfg
    cpu = ctrl.cpu()
    data = dict(cpu1=bench(cpu, 1, cfg.warmup, cfg.single_repeats),
                cpu256=bench(cpu, 256, min(3, cfg.warmup), cfg.batch_repeats))
    if ctrl.c.K.device.type == "cuda":
        data["gpu256"] = bench(ctrl, 256, min(3, cfg.warmup), cfg.batch_repeats)
    return data


def model_bytes(ctrl):
    # 在线所需的权重、系数和查询表，不包含构建器缓存、临时激活与分配器开销。
    c = ctrl.c
    arrays = []
    if ctrl.grid is not None:
        arrays.extend(ctrl.grid.buffers())
    if ctrl.net is not None:
        arrays.extend(ctrl.net.parameters())
        arrays.append(c.center)
        if ctrl.name != DIRECT:
            arrays.extend((c.P, c.offset, c.active))
    if ctrl.name in (LQR, APF, MP16, MP128):
        arrays.append(c.gain)
    if ctrl.name in (APF, MP16, MP128):
        arrays.extend((c.route, c.center))
    if ctrl.name in (MP16, MP128):
        arrays.extend((c.P, c.offset))
    if ctrl.name in (ONE, MP16, MP128):
        arrays.extend((c.K, c.c, c.bv))
    return sum(t.numel() * t.element_size() for t in arrays)


@torch.no_grad()
def grid_errors(ctrl, grid, states):
    """公共 ID 测试集的 LQR 轨迹切片，比较同一 (tau,x)；相对误差为汇总 L2。"""
    truth, actions, values, estimates = [], [], [], []
    rng = generator(ctrl.c, 611009)
    for t, x in states:
        truth.append(grid.action(t, x))
        actions.append(ctrl(t, x, rng))
        if ctrl.net is not None and not ctrl.net.direct:
            values.append(grid(t, x))
            estimates.append(ctrl.net(ctrl.c, t, x))
        elif ctrl.name == GRID:
            values.append(grid(t, x))
            estimates.append(values[-1])
    ref, actual = torch.cat(truth), torch.cat(actions)
    rmse = (actual - ref).square().mean().sqrt()
    result = dict(action_rmse=rmse.item(), action_rel=(rmse/ref.square().mean().sqrt().clamp_min(1e-12)).item(),
                  points=len(ref))
    if values:
        val = torch.cat(values)
        result["value_rel"] = ((torch.cat(estimates) - val).norm() / val.norm().clamp_min(1e-12)).item()
    return result


def evaluate(ctrl, seed, datasets, offline, grid, states):
    data = {}
    for domain, paths in datasets.items():
        cost, hit, _, outside = rollout(ctrl, paths, 500_000 + (domain == "OOD"))
        data[domain] = dict(cost=cost.double().cpu().tolist(), hit=hit.cpu().tolist())
        if ctrl.name == GRID:
            data[domain]["outside_query_fraction"] = outside.item()
            # OOD 的 sigma 改变。名义 PDE 与 MC 的一致性只在 ID 检查。
            data[domain]["grid_initial_values"] = grid(T, paths[0]).cpu().tolist()
    return dict(method=ctrl.name, seed=seed, metrics=data, offline_s=offline,
                bytes=model_bytes(ctrl), timing=timings(ctrl),
                grid_errors=grid_errors(ctrl, grid, states) if grid else {})


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def run_dimension(d, cfg, seeds, device, out, result):
    start = time.perf_counter()
    c = Chain(d).to(device)
    sync(device)
    lqr_s = time.perf_counter() - start
    path_seeds = {"ID": 310_000 + d, "OOD": 320_000 + d, "validation": 330_000 + d}
    datasets = {key: fixed_paths(c, cfg.paths, cfg.eval_steps, path_seeds[key], key == "OOD")
                for key in ("ID", "OOD")}
    validation = fixed_paths(c, cfg.validation, cfg.eval_steps, path_seeds["validation"])
    base = Controller(LQR, c, cfg)
    start = time.perf_counter()
    best, scores = tune_apf(c, cfg, validation)
    sync(device)
    tune_s = time.perf_counter() - start
    grid, states = None, []
    dim = dict(d=d, path_seeds=path_seeds, lqr_s=lqr_s, apf_tuning_s=tune_s, apf=best,
               validation=scores, grid_slice_bytes=4 * cfg.nodes**d,
               grid_history_bytes=4 * (cfg.grid_steps + 1) * cfg.nodes**d, runs=[], dual=[])
    result["dimensions"].append(dim)
    classical = [(base, lqr_s)]
    if d == 4:
        start = time.perf_counter()
        grid = Grid4D(cfg.nodes, cfg.grid_steps).to(device)
        sync(device)
        grid_s = time.perf_counter() - start
        classical.append((Controller(GRID, c, cfg, grid=grid), grid_s))
        _, _, states, _ = rollout(base, datasets["ID"], 0, collect=True)
    for method in (APF, MP16, MP128):
        ctrl = Controller(method, c, cfg, rep=best["rep"], look=best["look"])
        classical.append((ctrl, lqr_s + tune_s))
    for ctrl, seconds in classical:
        dim["runs"].append(evaluate(ctrl, None, datasets, seconds, grid, states))
    write_json(out / "results.json", result)
    for seed in seeds:
        for method in (DIRECT, PINN, GRAD):
            print(f"d={d}  seed={seed}  {method}", flush=True)
            net, fit = train(method, c, cfg, seed)
            if method != DIRECT:
                x = datasets["ID"][0]
                error = (net(c, 0., x) - c.terminal(x)).abs().max().item()
                fit["terminal_max_abs"] = error
                if not torch.allclose(net(c, 0., x), c.terminal(x), atol=1e-5, rtol=2e-6):
                    raise ArithmeticError("终端条件自检失败")
            weight = out / "weights" / f"d{d}_{method}_{seed}.pt"
            weight.parent.mkdir(exist_ok=True)
            torch.save(net.state_dict(), weight)
            for name in ((GRAD, ONE) if method == GRAD else (method,)):
                ctrl = Controller(name, c, cfg, net=net)
                run = evaluate(ctrl, seed, datasets, fit["train_s"] + (0 if name == DIRECT else lqr_s),
                               grid, states)
                run.update(fit=fit, weights=str(weight.relative_to(out)))
                dim["runs"].append(run)
            if method == GRAD:
                dim["dual"].append(dict(seed=seed, domains={
                    key: dual_search(net, c, cfg, paths) for key, paths in datasets.items()}))
            write_json(out / "results.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--dims", nargs="+", type=int, choices=DIMS)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args(argv)
    if __package__:
        from .hjb_advantage_report import generate
    else:
        from hjb_advantage_report import generate
    out = args.out.resolve()
    if args.mode == "report":
        generate(out)
        return
    cfg = SMOKE if args.mode == "smoke" else Config()
    dims = args.dims or ([4, 16] if cfg.smoke else DIMS)
    seeds = args.seeds or (SEEDS[:1] if cfg.smoke else SEEDS)
    if len(set(seeds)) != len(seeds) or len(set(dims)) != len(dims):
        parser.error("维数与种子列表应各自唯一")
    if any(seed < 0 or seed > 2**32 - 1 for seed in seeds):
        parser.error("随机种子需在 0 到 2**32-1 之间")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 Python 环境无法使用 CUDA")
    if out.exists() and any(out.iterdir()):
        parser.error("输出目录已有文件，请为新训练指定空目录；已有结果可用 report 重绘")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    import scipy
    import matplotlib
    result = dict(schema=1, mode=args.mode, complete=False, config=asdict(cfg), dims=dims, seeds=seeds,
                  device=device, hardware=torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
                  platform=platform.platform(), python=sys.version, torch=torch.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, matplotlib=matplotlib.__version__, cuda=torch.version.cuda,
                  cpu_threads=torch.get_num_threads(), rng=dict(training_offset=100000, segments_offset=200000,
                  planning_ID=500000, planning_OOD=500001, timing=710007, grid_errors=611009),
                  command=subprocess.list2cmdline([sys.executable, *sys.argv]),
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob("hjb_advantage*.py")}, dimensions=[])
    start = time.perf_counter()
    write_json(out / "results.json", result)
    for d in dims:
        run_dimension(d, cfg, seeds, device, out, result)
    result.update(complete=True, experiment_s=time.perf_counter() - start)
    write_json(out / "results.json", result)
    generate(out)
    print(f"{out}  实验与报告 {time.perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
