"""只读核对论文第 6 节。主复算入口仍为 compare.py，不训练、不写权重。"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

SOLVERS = Path(__file__).resolve().parents[1] / "solvers"
sys.path.insert(0, str(SOLVERS))
import hjb_solver as hjb


def check_scalar_lq():
    # 独立从终点往回消去动作，再向前递推二阶矩，不调用 exact_action。
    h, variance = 1 / 20, 0.4**2 / 20
    p, c = 1.0, 0.0
    gains = []
    for _ in range(20):
        c += variance * p / 2
        k = h * p / (h + h**2 * p)
        p = h * k**2 + p * (1 - h * k)**2
        gains.append(k)
    moment, energy = 1.0, 0.0
    for k in reversed(gains):
        energy += h * k**2 * moment / 2
        moment = (1 - h * k)**2 * moment + variance
    np.testing.assert_allclose([p / 2 + c, energy + moment / 2], hjb.j_grid,
                               rtol=0, atol=1e-13)
    return dict(backward_cost=p / 2 + c, forward_cost=energy + moment / 2,
                exact_rms=math.sqrt(moment), exact_energy=energy)


def check_radial_origin():
    # 式（20）的拉普拉斯表示。s = y / (201 (1-y)) 覆盖 [0,∞)，
    # 和求解器按卡方半径积分的路径独立。
    x, w = np.polynomial.legendre.leggauss(128)
    y = (x + 1) / 2
    s = y / (201 * (1 - y))
    phi = w @ (np.exp(-s - 50 * np.log1p(4 * s)) / (201 * (1 - y)**2))
    value = -math.log(phi)
    ref = hjb.radial_reference(100)
    np.testing.assert_allclose(value, ref, rtol=0, atol=1e-11)
    return dict(laplace=value, radial=ref, abs_diff=abs(value - ref))


def check_grid(net):
    # 使用论文的 101 × 201 个点，包含两端，额外给出网格上的残差。
    t, x = torch.meshgrid(torch.linspace(0, 1, 101), torch.linspace(-2, 2, 201),
                          indexing="ij")
    t, x = (a.reshape(-1, 1).requires_grad_() for a in (t, x))
    v = hjb.pinn_value(net, t, x)
    vt, vx = torch.autograd.grad(v.sum(), (t, x), create_graph=True)
    vxx, = torch.autograd.grad(vx.sum(), x)
    residual = vt + 0.08 * vxx - vx.square() / 2
    init, value_rmse, action_rmse = hjb.test_pinn(net)
    return dict(initial_value=init, value_rmse=value_rmse, action_rmse=action_rmse,
                residual_rms=residual.detach().double().square().mean().sqrt().item())


def rollout(action):
    keys = ("rms", "energy", "cost_mc", "gap", "gap_half95", "paired",
            "paired_half95", "outside_at_decisions")
    return dict(zip(keys, hjb.evaluate_robot(action), strict=True))


def main():
    torch.set_num_threads(1)
    weights = torch.load(SOLVERS / "hjb_cpu.pt", map_location="cpu", weights_only=True)
    report = dict(scalar=check_scalar_lq(), radial=check_radial_origin(),
                  reference_mc=rollout(hjb.exact_action), networks=[])
    for name, width, action in (("pinn", 32, hjb.pinn_action),
                                ("direct", 24, hjb.direct_action)):
        for seed in hjb.seeds:
            net = hjb.mlp(width)
            net.load_state_dict(weights[name][seed])
            net.eval().requires_grad_(False)
            row = dict(model=name, seed=seed, params=sum(p.numel() for p in net.parameters()))
            if name == "pinn":
                row.update(check_grid(net))
            row.update(rollout(lambda t, x: action(net, t, x)))
            report["networks"].append(row)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
