"""学期论文 HJB 求解器。默认重训两个算例的 9 个网络，--eval 直接复测配套权重。"""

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


# PPT 第 2–7 页和第 13 页。机器人的动力学 dX = u dt + 0.4 dW。
def exact_value(t, x):
    return 0.5 * x.square() / (2-t) + 0.5 * sigma**2 * torch.log(2-t)

def exact_action(t, x):
    return -x / (2-t)

v_star = 0.25 + sigma**2 / 2 * math.log(2)
j_zero = (1 + sigma**2) / 2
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
    ref, idle = x.clone(), x.clone()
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
        idle = idle + noise
    cost = work + x.square()/2
    ref_cost = ref_work + ref.square()/2
    gap, gap_ci = mean_ci(advantage)
    paired, paired_ci = mean_ci(cost-ref_cost)
    saving, saving_ci = mean_ci(idle.square()/2 - cost)
    return (float(x.square().mean().sqrt()), float(work.mean()), float(cost.mean()),
            gap, gap_ci, paired, paired_ci, saving, saving_ci, float(outside.float().mean()))


def run_robot(checkpoint):
    print("\n[PPT 7、13] 机器人闭环。零控制、连续最优、20 步最优")
    print(f"{j_zero:.8f}   {v_star:.8f}   {j_grid:.8f}")
    print(f"仅有限更新频率引起的损失 = {j_grid-v_star:.8f}")
    for key, width, train, act in [
        ("pinn", 32, train_pinn, pinn_action),
        ("direct", 24, train_direct, direct_action),
    ]:
        gaps = []
        for seed in seeds:
            if checkpoint is None:
                print(f"训练 {key}，种子 {seed}", flush=True)
                net = train(seed)
            else:
                net = mlp(width)
                net.load_state_dict(checkpoint[key][seed])
            net.eval()
            if key == "pinn":
                value, ev, eu = test_pinn(net)
                print(f"PINN {seed}   V(0,1)={value:.7f}   值 RMSE={ev:.7f}   动作 RMSE={eu:.7f}")
            stats = evaluate_robot(lambda t, x: act(net, t, x))
            rms, energy, _, gap = stats[:4]
            gaps.append(gap)
            print(f"{key} {seed}   末端 RMS={rms:.4f}   控制成本={energy:.5f}   超额={gap:.8f}")
        # 式（17）。先汇总未舍入的同频率超额，再加上精确的 20 步基准。
        gap = sum(gaps) / len(gaps)
        print(f"{key} 三次均值   期望总成本={j_grid+gap:.6f}   超额={gap:.6f}")


# PPT 第 8–11、14、15 页。100 维对称算例 dX = 2u dt + √2 dW。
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
    return -math.log(mass @ np.exp(-terminal)), float(mass @ terminal)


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


@torch.no_grad()
def evaluate_bsde(net):
    rng = torch.Generator(device=device).manual_seed(91002)
    x = torch.zeros(n_paths, dim, device=device)
    idle = x.clone()
    energy = torch.zeros(n_paths, device=device)
    for i in range(n_steps):
        dw = math.sqrt(dt)*torch.randn(x.shape, generator=rng, device=device)
        r2 = x.square().sum(1)
        c = radial_coefficient(net, torch.full_like(r2, i*dt), r2)
        u = -c[:, None]*x/sqrt2
        energy += dt*u.square().sum(1)
        x = x + 2*dt*u + sqrt2*dw
        idle = idle + sqrt2*dw
    policy_cost = energy + torch.log((1+x.square().sum(1))/2)
    idle_cost = torch.log((1+idle.square().sum(1))/2)
    saving, half = mean_ci(idle_cost-policy_cost)
    return saving, half


@torch.no_grad()
def refresh_test(net, potential, samples=8192, chunk=512):
    # 同一批测试噪声在 3 个时间网格之间共享，固定网络权重。
    levels = (20, 40, 80)
    fine = max(levels)
    rng = torch.Generator(device=device).manual_seed(91003)
    saved = {n: [] for n in levels}
    for start in range(0, samples, chunk):
        count = min(samples-start, chunk)
        dw = torch.randn(fine, count, dim, device=device, generator=rng)/math.sqrt(fine)
        idle = sqrt2*dw.sum(0)
        idle_cost = torch.log((1+idle.square().sum(1))/2)
        for n in levels:
            x = torch.zeros_like(idle)
            energy = torch.zeros(count, device=device)
            increments = dw.reshape(n, fine//n, count, dim).sum(1)
            for i in range(n):
                r2 = x.square().sum(1)
                c = radial_coefficient(net, torch.full_like(r2, i/n), r2)
                u = -c[:, None]*x/sqrt2
                energy += u.square().sum(1)/n
                x = x + 2*u/n + sqrt2*increments[i]
            cost = energy + torch.log((1+x.square().sum(1))/2)
            saved[n].append(idle_cost - cost)
    ratios = []
    for n in levels:
        gain, half = mean_ci(torch.cat(saved[n]))
        ratios.append(gain / potential)
        print(f"{n:2}次   节省={gain:.8f} ± {half:.8f}"
              f"   收益比例={gain/potential:.3%} ± {100*half/potential:.3f} 个百分点")
    return ratios


def run_bsde(checkpoint):
    v100, j100 = radial_reference(dim)
    np.testing.assert_allclose([v100, j100], radial_reference(dim, 256), atol=1e-10, rtol=0)
    potential = j100 - v100
    print("\n[PPT 8–10、14] 100 维径向 Deep BSDE")
    print(f"最优={v100:.8f}   零控制={j100:.8f}   最多可省={potential:.8f}")
    for seed in seeds:
        if checkpoint is None:
            print(f"训练 BSDE，种子 {seed}", flush=True)
            net, y0 = train_bsde(seed)
        else:
            net = mlp(16)
            net.load_state_dict(checkpoint["bsde"][seed])
            y0 = checkpoint["y0"][seed]
        net.eval()
        if seed == seeds[0]:
            first_net = net
        gain, half = evaluate_bsde(net)
        print(f"种子 {seed}   y0={y0:.7f}   预测相对误差={abs(y0-v100)/abs(v100):.4%}")
        print(f"闭环成本={j100-gain:.8f}   节省={gain:.8f}   "
              f"实现比例={gain/potential:.3%} ± {100*half/potential:.3f} 个百分点")
    print("\n[PPT 11、15] 固定种子 11 的网络，另用 8192 条共享噪声轨迹。")
    ratios = refresh_test(first_net, potential)
    print(f"20 次到 80 次的提升 = {100*(ratios[-1]-ratios[0]):.2f} 个百分点")


def main():
    global device
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("robot", "bsde", "all"), default="all",
                        help="单独测试机器人或百维算例，默认两者都运行")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="复现论文请使用 CPU。CUDA 需 GPU 和对应的 PyTorch 安装")
    parser.add_argument("--eval", action="store_true",
                        help="跳过训练，载入本脚本同目录下的 hjb_cpu.pt")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前 PyTorch 无法使用 CUDA。请使用默认 CPU 模式。")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    checkpoint = None
    if args.eval:
        fn = Path(__file__).with_name("hjb_cpu.pt")
        if not fn.is_file():
            parser.error("请把 hjb_cpu.pt 放到脚本旁，或移除 --eval 从头训练。")
        checkpoint = torch.load(fn, map_location="cpu", weights_only=True)
    print(f"torch {torch.__version__}, numpy {np.__version__}, {device}, "
          f"{'载入已训练权重' if args.eval else '重新训练'}", flush=True)
    if args.case in ("all", "robot"):
        run_robot(checkpoint)
    if args.case in ("all", "bsde"):
        run_bsde(checkpoint)


if __name__ == "__main__":
    main()

