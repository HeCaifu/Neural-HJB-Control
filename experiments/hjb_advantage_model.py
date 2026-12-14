"""串联平面弹簧、带噪 LQR 基函数和同特征控制器。时间参数统一为剩余秒数。"""
import math

import torch
from torch import nn

T = 1.2
SIGMA = 0.50
CAP = 2.4
RADIUS = 0.25
CENTER = (-0.55, 0.04)
OBS_WEIGHT = 20.0
ALPHA = 0.25


def interpolate(table, tau):
    """标量时间共用一个矩阵；配点批次按行取矩阵，保留时间导数。"""
    steps = len(table) - 1
    if isinstance(tau, (float, int)):
        z = min(steps, max(0., tau * steps / T))
        i = min(int(z), steps - 1)
        return torch.lerp(table[i], table[i + 1], z - i)
    z = (tau.reshape(-1) * (steps / T)).clamp(0, steps)
    i = z.long().clamp(max=steps - 1)
    w = (z - i).reshape((-1,) + (1,) * (table.ndim - 1))
    return torch.lerp(table[i], table[i + 1], w)


def time_column(tau, x):
    if isinstance(tau, (float, int)):
        return x.new_full((len(x), 1), tau)
    return tau.reshape(-1, 1).expand(len(x), 1)


class Chain(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d, self.n, self.p = d, d // 4, d // 2
        n, p = self.n, self.p
        self.r = 0.12 / n
        eye = torch.eye(p, dtype=torch.float64)
        stiffness = 0.4 * torch.eye(n, dtype=torch.float64)
        coupling = torch.zeros_like(stiffness)
        for i in range(n - 1):
            k = 3.2 + 0.4 * i / max(1, n - 1)
            stiffness[i, i] += k
            stiffness[i + 1, i + 1] += k
            stiffness[i, i + 1] = stiffness[i + 1, i] = -k
            coupling[i, i + 1] = coupling[i + 1, i] = k
        K = torch.kron(stiffness, eye[:2, :2].contiguous())
        c = (0.6 + 0.1 * torch.arange(n, dtype=eye.dtype) / n).repeat_interleave(2)
        active = [2 * i + j for i in range(0, n, 2) for j in (0, 1)]
        self.m = len(active)
        bv = eye[:, active]
        share = coupling[::2].clone()
        share /= share.sum(0).clamp_min(1.)
        share[:, ::2] = torch.eye(len(range(0, n, 2)), dtype=eye.dtype)
        self.register_buffer("K", K.float())
        self.register_buffer("c", c.float())
        self.register_buffer("bv", bv.float())
        self.register_buffer("active", torch.tensor(active))
        self.register_buffer("route", torch.kron(share, torch.eye(2, dtype=eye.dtype)).float())
        self.register_buffer("center", torch.tensor(CENTER))

        # 以剩余时间正向积分 P 和噪声常数，V_LQR = x' P x / 2 + b。
        A = torch.cat((torch.cat((0 * eye, eye), 1), torch.cat((-K, -c.diag()), 1)))
        B = torch.cat((torch.zeros_like(bv), bv))
        Q = torch.block_diag(1.2 * eye, 0.25 * eye) / n
        P = torch.block_diag(6 * eye, 1.5 * eye) / n
        b = P.new_zeros(())
        ps, bs = [P], [b]

        def rhs(mat):
            pb = mat @ B
            return (A.T @ mat + mat @ A - pb @ pb.T / self.r + Q,
                    0.5 * SIGMA**2 * mat.diagonal()[p:].sum())

        h = T / 400
        for _ in range(400):
            k1, b1 = rhs(P)
            k2, b2 = rhs(P + h * k1 / 2)
            k3, b3 = rhs(P + h * k2 / 2)
            k4, b4 = rhs(P + h * k3)
            P = P + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
            P = (P + P.T) / 2
            b = b + (h / 6) * (b1 + 2 * b2 + 2 * b3 + b4)
            ps.append(P)
            bs.append(b)
        ps = torch.stack(ps)
        self.register_buffer("P", ps.float())
        self.register_buffer("offset", torch.stack(bs).float())
        self.register_buffer("gain", (ps[:, [p + j for j in active]] / self.r).float())

    def initial(self, batch, rng, ood=False, explore=False):
        def uniform(width):
            return 2 * torch.rand(batch, width, device=self.K.device, generator=rng) - 1
        center = uniform(2)
        center[:, 0] = center[:, 0] * (0.25 if ood else 0.125) + (-1.10 if ood else -1.075)
        center[:, 1] *= 0.50 if ood else 0.30
        q = center.repeat(1, self.n) + (0.12 if ood else 0.06) * uniform(self.p)
        x = torch.cat((q, (0.65 if ood else 0.30) * uniform(self.p)), 1)
        if explore:
            global_x = torch.cat((1.25 * uniform(self.p), 1.5 * uniform(self.p)), 1)
            x = torch.where(uniform(1) < -0.40, global_x, x)
        return x

    def accel(self, q, v, thrust):
        return thrust - q @ self.K.T - ALPHA * q.pow(3) - v * self.c

    def step(self, x, u, h, kick):
        # 显式中点 RK2 仅作用于漂移。kick 已含 sigma * sqrt(h)。
        q, v = x.split(self.p, 1)
        thrust = u @ self.bv.T
        vm = v + (h / 2) * self.accel(q, v, thrust)
        am = self.accel(q + (h / 2) * v, vm, thrust)
        return torch.cat((q + h * vm, v + h * am + kick), 1)

    def geometry(self, q):
        return q.reshape(-1, self.n, 2) - self.center

    def obstacle(self, q):
        dist2 = self.geometry(q).square().sum(-1)
        return OBS_WEIGHT * torch.exp(-0.5 * dist2 / RADIUS**2).mean(1)

    def intrusion(self, x):
        return (self.geometry(x[:, :self.p]).square().sum(-1) <= RADIUS**2).any(1)

    def running(self, x, u):
        q, v = x.split(self.p, 1)
        return ((1.2 * q.square().sum(1) + 0.25 * v.square().sum(1)) / (2 * self.n)
                + self.obstacle(q) + (self.r / 2) * u.square().sum(1))

    def terminal(self, x):
        q, v = x.split(self.p, 1)
        return ((6 * q.square().sum(1) + 1.5 * v.square().sum(1)) / (2 * self.n)
                + 0.5 * self.obstacle(q))

    def quadratic(self, tau, x):
        P = interpolate(self.P, tau)
        px = x @ P if P.ndim == 2 else torch.bmm(P, x.unsqueeze(-1)).squeeze(-1)
        return 0.5 * (x * px).sum(1) + interpolate(self.offset, tau)

    def prior(self, tau, x):
        decay = math.exp(-2.5 * tau) if isinstance(tau, (float, int)) else (-2.5 * tau.flatten()).exp()
        return self.quadratic(tau, x) + 0.5 * decay * self.obstacle(x[:, :self.p])

    def feedback(self, grad):
        return (-grad[:, self.p:].index_select(1, self.active) / self.r).clamp(-CAP, CAP)

    def features(self, tau, x):
        q, v = x.split(self.p, 1)
        bodies = q.reshape(-1, self.n, 2)
        stretch = (bodies[:, 1:] - bodies[:, :-1]).flatten(1)
        return torch.cat((time_column(tau, x) / T, q / 1.4, v / 2,
                          stretch, self.geometry(q).flatten(1)), 1)

    def classical(self, tau, x, rep=0., look=0.):
        u = -(x @ interpolate(self.gain, tau).T)
        if rep:
            q, v = x.split(self.p, 1)
            delta = self.geometry(q + look * v)
            weight = torch.exp(-0.5 * delta.square().sum(-1, keepdim=True) / RADIUS**2)
            force = (OBS_WEIGHT / RADIUS**2) * (delta * weight).flatten(1)
            u = u + rep * (force @ self.route.T)
        return u.clamp(-CAP, CAP)


class Network(nn.Module):
    """共享特征与骨干。值头和直接动作头分别训练。物理参数单独共享。"""
    def __init__(self, chain, width, direct=False):
        super().__init__()
        self.direct = direct
        self.input = nn.Linear(1 + 2 * chain.d - 2, width)
        self.block = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                   nn.Linear(width, width))
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(width, chain.m if direct else 1))
        nn.init.normal_(self.output[-1].weight, std=0.01)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, chain, tau, x):
        z = self.input(chain.features(tau, x))
        y = self.output(z + self.block(z))
        if self.direct:
            return CAP * y.tanh()
        return chain.prior(tau, x) + time_column(tau, x).flatten() * y.flatten()


@torch.enable_grad()
def value_gradient(net, chain, tau, x, *, create_graph=False):
    # 训练伴随、对偶优化时应保留调用者的 x 链。纯推理调用者传入已 detach 的状态。
    if not x.requires_grad:
        x = x.detach().requires_grad_(True)
    value = net(chain, tau, x)
    return torch.autograd.grad(value.sum(), x, create_graph=create_graph)[0]


def gradient_action(net, chain, tau, x):
    return chain.feedback(value_gradient(net, chain, tau, x.detach())).detach()
