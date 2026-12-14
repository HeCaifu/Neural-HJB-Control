
import argparse
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn


# 与论文第 6 节参数一致。训练和测试用不同的随机数流。
device = torch.device("cpu")
seeds = (11, 23, 37)
n_paths = 32768
n_steps = 20
dt = 1 / n_steps
sigma = 0.4


def mlp(width):
    return nn.Sequential(nn.Linear(2, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, 1)).to(device)

def optimize(loss, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

def mean_ci(data):
    values = data.double()
    return values.mean().item(), 1.96 * values.std().item() / math.sqrt(values.numel())


def exact_value(t, x):
    return 0.5 * x.square() / (2-t) + 0.5 * sigma**2 * torch.log(2-t)

def exact_action(t, x):
    return -x / (2-t)

v_star = 0.25 + sigma**2 / 2 * math.log(2)
j_grid = 0.25 + sigma**2 / 2 * sum(dt / (1 + k*dt) for k in range(n_steps))


# PINN 用终端条件构造输出，最小化 HJB 残差平方，再自动求导得到速度。
def pinn_value(net, t, x):
    features = torch.cat([2*t-1, x/2], dim=1)
    return x.square()/2 + (1-t)*net(features)

def derivative(v, variable, *, train):
    return torch.autograd.grad(v.sum(), variable, create_graph=train)[0]

def train_pinn(seed, steps=3000, batch=192):
    torch.manual_seed(seed)
    net = mlp(32)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [1800, 2600], gamma=0.25)
    for _ in range(steps):
        t = torch.rand(batch, 1, device=device, requires_grad=True)
        x = (4*torch.rand(batch, 1, device=device)-2).requires_grad_()
        value = pinn_value(net, t, x)
        vt, vx = torch.autograd.grad(value.sum(), (t, x), create_graph=True)
        vxx = derivative(vx, x, train=True)
        residual = vt + sigma**2 / 2 * vxx - vx.square()/2
        optimize(residual.square().mean(), optimizer)
        schedule.step()
    return net

def pinn_action(net, t, x):
    with torch.enable_grad():
        x = x.detach().requires_grad_()
        return -derivative(pinn_value(net, t, x), x, train=False)

def test_pinn(net):
    t, x = torch.meshgrid(torch.linspace(0, 1, 101, device=device),
                          torch.linspace(-2, 2, 201, device=device), indexing="ij")
    t, x = t.reshape(-1, 1), x.reshape(-1, 1)
    with torch.no_grad():
        error = pinn_value(net, t, x) - exact_value(t, x)
        value_rmse = error.square().mean().sqrt().item()
        action_rmse = (pinn_action(net, t, x)-exact_action(t, x)).square().mean().sqrt().item()
        init = pinn_value(net, torch.zeros_like(t[:1]), torch.ones_like(x[:1])).item()
    return init, value_rmse, action_rmse


# 直接策略网络以动作作为输出。反向传播穿过全部 20 步仿真。
def direct_action(net, t, x):
    return net(torch.cat([2*t-1, x/2], dim=1))

def train_direct(seed, steps=700, batch=256):
    torch.manual_seed(seed)
    net = mlp(24)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [450, 620], gamma=0.25)
    for _ in range(steps):
        x = torch.ones(batch, 1, device=device)
        energy = torch.zeros_like(x)
        for i in range(n_steps):
            u = direct_action(net, torch.full_like(x, i*dt), x)
            energy = energy + 0.5 * dt * u.square()
            x = x + dt*u + sigma * math.sqrt(dt)*torch.randn_like(x)
        optimize((energy + x.square()/2).mean(), optimizer)
        schedule.step()
    return net


@torch.no_grad()
def evaluate_robot(action):
    # 所有策略共享这组测试噪声。在相同的初始状态、同一条噪声路径上配对。
    rng = torch.Generator(device=device).manual_seed(91001)
    x = torch.ones(n_paths, 1, device=device)
    ref = x.clone()
    work, ref_work, advantage = (torch.zeros_like(x) for _ in range(3))
    outside = torch.zeros_like(x, dtype=torch.bool)
    for i in range(n_steps):
        t = torch.full_like(x, i*dt)
        noise = sigma * math.sqrt(dt)*torch.randn(x.shape, generator=rng, device=device)
        u = action(t, x)
        ref_u = exact_action(t, ref)
        outside |= x.abs() > 2
        # 离散 Bellman 配方。下一时刻二次项系数为 1/(2-t-dt)。
        advantage += 0.5*dt*(1+dt/(2-t-dt))*(u-exact_action(t, x)).square()
        work += 0.5*dt*u.square()
        ref_work += 0.5*dt*ref_u.square()
        x = x + dt*u + noise
        ref = ref + dt*ref_u + noise
    cost = work + x.square()/2
    ref_cost = ref_work + ref.square()/2
    gap, gap_ci = mean_ci(advantage)
    paired, paired_ci = mean_ci(cost-ref_cost)
    return (float(x.square().mean().sqrt()), float(work.mean()), float(cost.mean()),
            gap, gap_ci, paired, paired_ci, float(outside.float().mean()))


def radial_reference(d, nodes=192):
    # R=||W_1|| 的密度，积分变量为半径，取 [0, sqrt(d)+14]。
    s, weights = np.polynomial.legendre.leggauss(nodes)
    scale = (math.sqrt(d)+14)/2
    radius = scale*(s+1)
    log_density = ((d-1)*np.log(radius)-radius**2/2
                   -(d/2-1)*math.log(2)-math.lgamma(d/2))
    mass = scale*weights*np.exp(log_density)
    assert abs(mass.sum()-1) < 1e-10
    terminal = np.log((1+2*radius**2)/2)
    return -math.log(mass @ np.exp(-terminal))


dim = 100
sqrt2 = math.sqrt(2)

def radial_coefficient(net, time, radius_sq):
    features = torch.stack([2*time-1, radius_sq/dim], dim=-1)
    return net(features).squeeze(-1)/dim

def train_bsde(seed, steps=1500, batch=128):
    torch.manual_seed(seed)
    net = mlp(16)
    # 初值可训练。log(d) 仅用于给出终端成本的量级。
    y0 = nn.Parameter(torch.tensor(math.log(dim), device=device, dtype=torch.float32))
    optimizer = torch.optim.Adam([*net.parameters(), y0], lr=0.005)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, [900, 1300], gamma=0.25)
    time = (torch.arange(n_steps, device=device)*dt).expand(batch, -1)
    for _ in range(steps):
        dw = math.sqrt(dt)*torch.randn(batch, n_steps, dim, device=device)
        future = sqrt2*torch.cumsum(dw, dim=1)
        x = torch.cat([torch.zeros_like(future[:, :1]), future[:, :-1]], dim=1)
        r2 = x.square().sum(-1)
        coeff = radial_coefficient(net, time, r2)
        # Z_i=coeff_i * X_i。通过内积与范数计算，不必再存一个 Z 张量。
        y_end = y0 + (0.5*dt*coeff.square()*r2 + coeff*(x*dw).sum(-1)).sum(1)
        target = torch.log((1 + future[:, -1].square().sum(-1))/2)
        optimize((y_end-target).square().mean(), optimizer)
        schedule.step()
    return net, y0.item()


