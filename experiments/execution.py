"""多场所限时卖出。合成市场，风险中性，时间与初始库存都归一为 1。"""
import argparse
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [11, 23, 37]
EVAL = 91213
# 未按结果筛选市场，容量与速率的顺序打乱，避免同一总容量决定全部未来。
WEIGHTS = np.array([20, 17, 15, 13, 12, 10, 8, 5], dtype=float) / 100
RATES = np.array([0.4, 2.8, 1.6, 0.7, 3.2, 1.1, 2.1, 0.55])
LOW, HIGH = 0.35, 1.65
D = len(RATES)
S = 2**D
STATES = np.arange(S)
BITS = (STATES[:, None] >> np.arange(D)) & 1
NEIGHBOURS = STATES[:, None] ^ (1 << np.arange(D))
CAP = WEIGHTS * np.where(BITS, HIGH, LOW)
C = CAP.sum(1)
Q = csr_matrix((np.tile(RATES, S), (STATES.repeat(D), NEIGHBOURS.ravel())),
               shape=(S, S)) - scipy.sparse.eye(S, format="csr") * RATES.sum()
T = torch.float64


def step_market(n):
    """精确计算保持一段时的平均冲击系数及末状态转移，每个场所独立翻转。"""
    h = 1 / n
    z = 2 * RATES * h
    avg = -np.expm1(-z) / z
    mid = (1 / LOW + 1 / HIGH) / (2 * WEIGHTS)
    rbar = mid + (1 / CAP - mid) * avg
    inv = 1 / rbar
    ch = inv.sum(1)
    # 低位是场所 0。对照另用全矩阵验证。
    P = np.ones((1, 1))
    for p in -np.expm1(-z) / 2:
        P = np.kron([[1-p, p], [p, 1-p]], P)
    np.testing.assert_allclose(P.sum(1), 1, atol=1e-13)
    return P, rbar, ch, inv / ch[:, None]


def future(v, n):
    """P v 的张量积实现。"""
    x = v.copy()
    for i, p in enumerate(-np.expm1(-2 * RATES / n) / 2):
        x = x + p * (x[NEIGHBOURS[:, i]] - x)
    return x


def backward(n):
    P, rbar, ch, split = step_market(n)
    a = np.zeros((n + 1, S))
    frac = np.zeros_like(a)
    frac[1], a[1] = 1, n / ch
    for k in range(2, n + 1):
        d = future(a[k - 1], n)
        a[k] = d / (1 + ch * d / n)
        frac[k] = ch * a[k] / n
    np.testing.assert_allclose(P @ a[-1], future(a[-1], n), atol=1e-12)
    return a, frac, (P, rbar, ch, split)


def fixed_policy_cost(frac, split, n, rbar):
    """从 q=1、给定状态出发，递推期望成本。frac 为当前库存的区间卖出比例。"""
    coeff = n * (rbar * split**2).sum(1)
    v = np.zeros(S)
    for f in frac[1:]:
        v = coeff * f**2 + (1 - f)**2 * future(v, n)
    return v


def reference(tau, tol):
    """独立连续时间参考。b=tau*a 解除必清仓终端的奇性。"""
    b0 = 1 / C
    eps = 1e-8
    def rhs(t, b):
        return Q @ b + b * (1 - C * b) / t
    sol = solve_ivp(rhs, (eps, 1.), b0 + eps * (Q @ b0) / 2,
                    method="DOP853", rtol=tol, atol=tol / 20, t_eval=tau)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def make_net():
    return nn.Sequential(nn.Linear(D + 2, 32), nn.Tanh(), nn.Linear(32, 32),
                         nn.Tanh(), nn.Linear(32, 1)).to(dtype=T)


def features():
    # 仅使用当前可观测状态、容量和剩余时间。无解析解标签。
    return torch.tensor(np.column_stack((BITS * 2 - 1, C - 1)), dtype=T)


def output(net, t, x):
    return net(torch.cat((2 * t - 1, x), 1))[:, 0]


def residual_fn(net):
    x = features()
    c = torch.tensor(C, dtype=T)
    edges = torch.tensor(NEIGHBOURS, dtype=torch.long)
    rates = torch.tensor(RATES, dtype=T)

    def residual(t, idx):
        # b=exp(t*z)/C；R=(b_t-Qb+b(Cb-1)/t)/b。只对自身分支的时间求导。
        t = t.detach().requires_grad_(True)
        z = output(net, t, x[idx])
        dz = torch.autograd.grad(z.sum(), t, create_graph=True)[0][:, 0]
        j = edges[idx]
        tn = t.detach().repeat_interleave(D, 0)
        zn = output(net, tn, x[j.flatten()]).view(-1, D)
        tau = t[:, 0]
        ratio = torch.exp(tau[:, None] * (zn - z[:, None])) * c[idx, None] / c[j]
        return z + tau * dz + torch.expm1(tau * z) / tau - ((ratio - 1) * rates).sum(1)
    return residual


def train(seed, steps):
    torch.manual_seed(seed)
    net = make_net()
    res = residual_fn(net)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    log = []
    start = perf_counter()
    for i in range(steps):
        if i in (steps * 2 // 3, steps * 9 // 10):
            opt.param_groups[0]["lr"] *= 0.25
        t = torch.rand((192, 1), dtype=T).clamp_min(1e-9)
        idx = torch.randint(S, (192,))
        opt.zero_grad(set_to_none=True)
        loss = res(t, idx).square().mean()
        loss.backward()
        opt.step()
        if i % 100 == 0 or i == steps-1:
            log.append([i + 1, float(loss.detach())])
    # 固定配点上的 L-BFGS 精修，不接触 DP 或 ODE 标签。
    t = torch.rand((1024, 1), dtype=T).clamp_min(1e-9)
    idx = torch.randint(S, (1024,))
    lbfgs = torch.optim.LBFGS(net.parameters(), max_iter=120, line_search_fn="strong_wolfe")
    def closure():
        lbfgs.zero_grad(set_to_none=True)
        loss = res(t, idx).square().mean()
        loss.backward()
        return loss
    lbfgs.step(closure)
    elapsed = perf_counter()-start
    net.eval()
    return net, dict(seed=seed, train_s=elapsed, adam_log=log,
                     lbfgs_steps=lbfgs.state[next(net.parameters())]["n_iter"],
                     params=sum(p.numel() for p in net.parameters()))


def predict(net, tau):
    t = torch.tensor(tau, dtype=T).repeat_interleave(S).view(-1, 1)
    with torch.no_grad():
        z = output(net, t, features().repeat(len(tau), 1))
        return (t[:, 0] * z).exp().view(-1, S).numpy() / C


def residual_rms(net):
    res = residual_fn(net)
    errors = [res(torch.full((S,1), (i + .5)/32, dtype=T), torch.arange(S)).detach()
              for i in range(32)]
    return torch.cat(errors).square().mean().sqrt().item()


def hold(b, n):
    # u_i=c_i V_q/2=q*c_i*b/tau。最后一步全部卖出，其他步防止卖空。
    raw = C * b / np.arange(1, n + 1)[:, None]
    f = np.zeros((n + 1, S))
    f[1:] = np.minimum(raw, 1)
    f[1] = 1
    return f, CAP / C[:, None]


def one_step(b, n, market):
    # 一步随机前瞻，直接求条件期望。含精确转移模型，非纯网络推理。
    ch = market[2]
    f = np.zeros((n+1, S))
    f[1] = 1
    for k in range(2, n+1):
        d = future(b[k-2] * n/(k-1), n)
        f[k] = ch * d / (n + ch * d)
    return f, market[3]


def run_mc(n, paths, policies):
    """各策略在同一连续时间马尔可夫链上计费。条件于跳数的分段长度服从 Dirichlet。"""
    rng = np.random.default_rng(EVAL)
    names = list(policies)
    state = rng.integers(S, size=paths)
    remain = np.ones((len(names), paths))
    cost = np.zeros_like(remain)
    sample = dict(state=[], capacity=[], remaining={m:[1.] for m in names})
    for k in range(n, 0, -1):
        jumps = rng.poisson(RATES/n, (paths, D))
        same = np.ones_like(jumps, dtype=float)
        mask = jumps > 0
        j = jumps[mask]
        same[mask] = rng.beta(j // 2 + 1, (j + 1) // 2)
        realized = same / CAP[state] + (1 - same) / CAP[(S-1) ^ state]
        sample["state"].append(int(state[0]))
        sample["capacity"].append(float(C[state[0]]))
        for l, (name, (frac, split)) in enumerate(policies.items()):
            amount = remain[l] * frac[k, state]
            cost[l] += n * amount**2 * (realized * split[state]**2).sum(1)
            remain[l] -= amount
            sample["remaining"][name].append(float(remain[l, 0]))
        state ^= ((jumps % 2) * (1 << np.arange(D))).sum(1)
    assert np.max(np.abs(remain)) < 1e-12
    out = {}
    for name, obs in zip(names, cost):
        row = dict(mc_mean=obs.mean(), half95=1.96*obs.std(ddof=1)/math.sqrt(paths))
        for other in ["DP", "TWAP", "NN11", "ODE"]:
            diff = obs - cost[names.index(other)]
            row["minus_"+other] = [diff.mean(), 1.96*diff.std(ddof=1)/math.sqrt(paths)]
        out[name] = row
    return out, sample


def timing(net, frac, n):
    """常驻单例，返回当前卖出比例与分配向量。DP 可查表，神经亦可预先建表。"""
    rng = np.random.default_rng(92053)
    pairs = list(zip(rng.integers(1,n+1,1100), rng.integers(S,size=1100)))
    x = features()
    tt = torch.arange(n+1,dtype=T).view(-1,1)/n
    split = step_market(n)[3]
    def measure(fn):
        times=[]
        for k,j in pairs:
            start=perf_counter()
            value=fn(k,j)
            times.append((perf_counter()-start)*1e6)
            assert np.isfinite(value).all()
        return np.percentile(times[100:],[50,95]).tolist()
    with torch.no_grad():
        def nn_act(k,j):
            y=output(net,tt[k:k+1],x[j:j+1]).item()
            return min(1,math.exp(k*y/n)/k) * (CAP[j]/C[j]) if k>1 else CAP[j]/C[j]
        return dict(dp_table_us=measure(lambda k,j:frac[k,j]*split[j]),
                    nn_live_us=measure(nn_act))


def main(args):
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps",type=int,default=1500)
    parser.add_argument("--paths",type=int,default=16384)
    a=parser.parse_args(args)
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    tic=perf_counter()
    result=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, platform=platform.platform(), device="CPU",
                threads=1, command=subprocess_command(), weights=WEIGHTS.tolist(),
                rates=RATES.tolist(), depth=[LOW,HIGH], paths=a.paths, evaluate_seed=EVAL,
                train_seeds=SEEDS, steps=a.steps, train=[], grids={},
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save():
        (a.out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    nets={}
    for seed in SEEDS:
        net, record=train(seed,a.steps)
        nets[seed]=net
        record["residual_rms"]=residual_rms(net)
        np.savez(a.out/f"model_{seed}.npz", **{k:v.numpy() for k,v in net.state_dict().items()})
        result["train"].append(record)
        print(seed, record["train_s"],record["residual_rms"],flush=True)
    tau=np.arange(1,121)/120
    t0=perf_counter()
    ref=reference(tau,1e-10)
    result["ode_s"]=perf_counter()-t0
    result["ode_refine_max"]=float(np.max(np.abs(ref-reference(tau,1e-12))))
    result["continuous_optimal"]=float(ref[-1].mean())
    for seed,record in zip(SEEDS,result["train"]):
        b=predict(nets[seed],tau)
        record.update(b_rmse=float(np.sqrt(np.mean((b-ref)**2))),
                      b_rel_l2=float(np.linalg.norm(b-ref)/np.linalg.norm(ref)),
                      b_max_abs=float(np.abs(b-ref).max()),initial_mean_value=float(b[-1].mean()))
    for n in [15,30,60,120]:
        t0=perf_counter()
        exact,frac,market=backward(n)
        dp_s=perf_counter()-t0
        grid=ref[120//n-1::120//n]
        twap=np.zeros_like(frac)
        twap[1:]=1/np.arange(1,n+1)[:,None]
        policies={"DP":(frac,market[3]), "TWAP":(twap,market[3]), "ODE":hold(grid,n),
                  "ODE1":one_step(grid,n,market)}
        for seed,net in nets.items():
            b=predict(net,np.arange(1,n+1)/n)
            policies[f"NN{seed}"]=hold(b,n)
            policies[f"LOOK{seed}"]=one_step(b,n,market)
        row={"dp_s":dp_s, "cost":{}}
        for key, (f,w) in policies.items():
            assert np.all((f>=0)&(f<=1)) and np.allclose(f[1],1)
            np.testing.assert_allclose(w.sum(1),1)
            v=fixed_policy_cost(f,w,n,market[1])
            assert (v>=exact[-1]-1e-10).all()
            if key=="DP": np.testing.assert_allclose(v,exact[-1],rtol=1e-12)
            row["cost"][key]=v.mean()
        if n==30:
            row["mc"],row["example"]=run_mc(n,a.paths,policies)
            row["timing"]=timing(nets[11],frac,n)
            row["states"]={str(j): {key:float(f[n,j]) for key,(f,_) in policies.items()}
                           for j in (0,S-1)}
        result["grids"][n]=row
        print(n, row["cost"], flush=True)
    result["total_s"]=perf_counter()-tic
    save()


def subprocess_command():
    import subprocess
    return subprocess.list2cmdline(["python", *sys.argv])
