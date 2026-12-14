"""4D 分裂半拉格朗日 HJB。构表在 CPU，在线四线性插值可在 CPU/GPU。"""
import numpy as np
import torch
from torch import nn

if __package__:
    from .hjb_advantage_model import ALPHA, CAP, CENTER, OBS_WEIGHT, RADIUS, SIGMA, T
else:
    from hjb_advantage_model import ALPHA, CAP, CENTER, OBS_WEIGHT, RADIUS, SIGMA, T

LIMITS = ((-1.8, 1.0), (-1.3, 1.3), (-2.8, 2.8), (-2.8, 2.8))


def shift_stencil(axis, departure, coords):
    """有界 Catmull–Rom 三次插值。控制过冲，边界外取最近边界值。"""
    line = coords[axis]
    z = np.clip((departure - line.min()) / (line.max() - line.min()) * (line.size - 1),
                0, line.size - 1)
    i = np.minimum(np.floor(z).astype(np.intp), line.size - 2)
    w = z - i
    weights = [(-w + 2*w**2 - w**3)/2, 1 - 2.5*w**2 + 1.5*w**3,
               (w + 4*w**2 - 3*w**3)/2, (-w**2 + w**3)/2]
    indices = [np.clip(i + k, 0, line.size - 1) for k in (-1, 0, 1, 2)]

    def shift(arr):
        left = np.take_along_axis(arr, indices[1], axis=axis)
        right = np.take_along_axis(arr, indices[2], axis=axis)
        val = weights[1] * left + weights[2] * right
        for j in (0, 3):
            val += weights[j] * np.take_along_axis(arr, indices[j], axis=axis)
        return np.clip(val, np.minimum(left, right), np.maximum(left, right)).astype(np.float32)
    return shift


def diffuse(arr, axis, a):
    """(I - a D2) 的 Thomas 解，速度两端使用反射虚点。"""
    v = np.moveaxis(arr, axis, 0).copy()
    n = len(v)
    superdiag = np.full(n, -a)
    superdiag[0] = -2*a
    pivot = 1 + 2*a
    v[0] /= pivot
    for i in range(1, n):
        superdiag[i - 1] /= pivot
        lower = -2*a if i == n - 1 else -a
        pivot = 1 + 2*a - lower * superdiag[i - 1]
        v[i] = (v[i] - lower * v[i - 1]) / pivot
    for i in reversed(range(n - 1)):
        v[i] -= superdiag[i] * v[i + 1]
    return np.moveaxis(v, 0, axis)


def minimize_axis(arr, axis, h, dv, r):
    """h*CAP <= dv 时，左右各一段线性插值加二次控制代价可精确极小化。"""
    v = np.moveaxis(arr, axis, 0)
    slope = np.diff(v, axis=0) / dv
    right_u = np.clip(-slope / r, 0, CAP)
    left_u = np.clip(-slope / r, -CAP, 0)
    best = v.copy()
    best[:-1] = np.minimum(best[:-1], v[:-1] + h * right_u * (slope + 0.5*r*right_u))
    best[1:] = np.minimum(best[1:], v[1:] + h * left_u * (slope + 0.5*r*left_u))
    return np.moveaxis(best, 0, axis)


class Grid4D(nn.Module):
    def __init__(self, nodes, steps):
        super().__init__()
        self.nodes, self.steps = nodes, steps
        h = T / steps
        axes = [np.linspace(lo, hi, nodes, dtype=np.float32) for lo, hi in LIMITS]
        coords = np.meshgrid(*axes, indexing="ij", sparse=True)
        qx, qy, vx, vy = coords
        dv = (LIMITS[2][1] - LIMITS[2][0]) / (nodes - 1)
        if h * CAP > dv:
            raise ValueError("控制分裂跨过一个速度网格，请增加网格时间步数")
        quad_q, quad_v = qx**2 + qy**2, vx**2 + vy**2
        obs = OBS_WEIGHT * np.exp(-0.5 * ((qx - CENTER[0])**2 + (qy - CENTER[1])**2) / RADIUS**2)
        run = 0.5 * (1.2 * quad_q + 0.25 * quad_v) + obs
        table = np.empty((steps + 1,) + (nodes,) * 4, dtype=np.float32)
        table[0] = 0.5 * (6 * quad_q + 1.5 * quad_v + obs)
        pos, vel = [], []
        for j in (0, 1):
            q, v = coords[j], coords[j + 2]
            pos.append(shift_stencil(j, q + 0.5 * h * v, coords))
            c = 0.6
            vh = np.exp(-c*h) * v + np.expm1(-c*h) / c * (0.4*q + ALPHA*q**3)
            vel.append(shift_stencil(j + 2, vh, coords))
        for i in range(steps):
            layer = table[i]
            for j in (2, 3):
                layer = diffuse(layer, j, 0.5 * SIGMA**2 * h / dv**2)
            for shift in (*pos, *vel, *pos):
                layer = shift(layer)
            for j in (2, 3):
                layer = minimize_axis(layer, j, h, dv, 0.12)
            table[i + 1] = layer + h * run
        self.register_buffer("values", torch.from_numpy(table.reshape(-1)))
        limits = torch.tensor(LIMITS)
        self.register_buffer("lo", limits[:, 0])
        self.register_buffer("dx", (limits[:, 1] - limits[:, 0]) / (nodes - 1))
        self.register_buffer("bits", torch.tensor([[int(i >> k) & 1 for k in range(4)]
                                                   for i in range(16)]))
        self.register_buffer("stride", torch.tensor([nodes**k for k in (3, 2, 1, 0)]))
        self.register_buffer("corners", self.bits @ self.stride)

    def forward(self, tau, x):
        z = ((x - self.lo) / self.dx).clamp(0, self.nodes - 1)
        i = z.long().clamp(max=self.nodes - 2)
        w = (z - i).unsqueeze(1)
        weights = torch.where(self.bits.bool(), w, 1 - w).prod(-1)
        addr = (i * self.stride).sum(1, keepdim=True) + self.corners
        t = min(self.steps, max(0., tau * self.steps / T))
        j = min(int(t), self.steps - 1)
        addr = addr + j * self.nodes**4
        vals = torch.lerp(self.values[addr], self.values[addr + self.nodes**4], t - j)
        return (weights * vals).sum(1)

    def action(self, tau, x):
        # 对四线性值作中心差分，跨越半个格宽，减小跨单元动作跳变。
        delta = torch.diag(self.dx)[2:] * 0.5
        points = x[:, None, :] + torch.cat((delta, -delta))[None, :, :]
        values = self(tau, points.reshape(-1, 4)).reshape(-1, 4)
        distance = ((x[:, 2:] + 0.5 * self.dx[2:]).clamp(max=LIMITS[2][1])
                    - (x[:, 2:] - 0.5 * self.dx[2:]).clamp(min=LIMITS[2][0]))
        # 域外使用投影边界处的单边导数。
        return (-(values[:, :2] - values[:, 2:]) / distance.clamp_min(1e-7) / 0.12).clamp(-CAP, CAP)
