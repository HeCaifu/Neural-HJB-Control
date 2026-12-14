"""袖口对准的连续 HJB 与 PINN。时间单位秒，位置单位 100 mm。"""
import math
import time
import numpy as np
from scipy.special import chndtr
import torch
from torch import nn

K = np.array([1.5, 3.0])              # 手速均值回复率
SIG = np.array([1.2, 0.8])            # 速度扩散
LAG = 0.15                            # 夹具响应时间
R = 0.25                              # 袖口半径 60 mm - 手部等效半径 35 mm
SD = 0.10                             # 最终横向未观测偏移的标准差
SPEED = 1.2
angles = np.arange(8) * (math.pi / 4)
U = SPEED * np.vstack((np.zeros(2), np.stack((np.cos(angles), np.sin(angles)), 1)))
LIMIT = 2.5
SEEDS = [11, 23, 37]


def F(t):
    return -np.expm1(-np.asarray(t)[..., None] * K) / K


def G(t):
    return -LAG * np.expm1(-np.asarray(t) / LAG)


def move(t, h):
    return h - G(t) + G(t - h)


def integrated_noise(t):
    """积分 ∫_0^t (F_j(s)*SIG_j)^2 ds。"""
    return (SIG / K)**2 * (t - 2 * F(t) - np.expm1(-2 * K * t) / (2 * K))


def target(r2):
    """最终圆盘命中概率，等于非中心卡方 CDF。"""
    return chndtr((R / SD)**2, 2., np.asarray(r2) / SD**2)


def make_net():
    return nn.Sequential(nn.Linear(3, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(),
                         nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1), nn.Sigmoid())


def probability(net, z):
    # 未知手速两个轴独立且动作集左右、上下反射不变，保留两个轴的不对称性。
    return net(torch.cat((2*z[:, :1]-1, z[:, 1:].square()*2), dim=1)).flatten()


def equation(net, z, training=True):
    """z=(剩余秒数,预测横移x,预测横移y)，返回 HJB 残差。"""
    z = z.detach().requires_grad_()
    p = probability(net, z)
    grad, = torch.autograd.grad(p.sum(), z, create_graph=True)
    diag = []
    for j in (1, 2):
        rr, = torch.autograd.grad(grad[:, j].sum(), z, create_graph=training, retain_graph=True)
        diag.append(rr[:, j])
    t = z[:, :1].detach()
    k = torch.as_tensor(K, dtype=z.dtype)
    sigma = torch.as_tensor(SIG, dtype=z.dtype)
    d = (-torch.expm1(-k*t)*sigma/k).square()
    trace = (torch.stack(diag, 1)*d).sum(1)
    u = torch.as_tensor(U, dtype=z.dtype)
    hmax = (-grad[:, 1:] @ u.T).amax(1)
    return grad[:, 0] - 0.5*trace + torch.expm1(-t[:, 0]/LAG)*hmax


def interior(count, rng):
    # 在可达边界附近和全空间窗口中混合采样。
    t = rng.random(count)
    theta = rng.uniform(0, math.pi/2, count)
    radius = np.abs(R+SPEED*(t-G(t))+rng.normal(0, 0.42, count))
    y = np.stack((radius*np.cos(theta), radius*np.sin(theta)), 1)
    y[:count//4] = rng.uniform(0, LIMIT, (count//4, 2))
    return torch.tensor(np.column_stack((t, y.clip(0, LIMIT))), dtype=torch.float32)


def endpoint(count, rng):
    y = rng.uniform(0, 0.55, (count,2))
    y[:count//5] = rng.uniform(0, LIMIT, (count//5, 2))
    z = np.column_stack((np.zeros(count),y))
    return torch.tensor(z,dtype=torch.float32), torch.tensor(target((y*y).sum(1)),dtype=torch.float32)


def train(seed, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    log = []
    start = time.perf_counter()

    def loss(z, b):
        zb, tb = b
        r = equation(net,z)
        err = probability(net,zb)-tb
        return r.square().mean() + 20*err.square().mean()

    for step in range(1,steps+1):
        if step in (int(.65*steps), int(.87*steps)):
            opt.param_groups[0]['lr'] *= .25
        opt.zero_grad(set_to_none=True)
        obj = loss(interior(256,rng),endpoint(128,rng))
        obj.backward()
        opt.step()
        if step == 1 or step % 200 == 0:
            log.append([step,float(obj.detach())])
    z, b = interior(2048,rng), endpoint(768,rng)
    polish = torch.optim.LBFGS(net.parameters(), max_iter=130, line_search_fn="strong_wolfe")
    def closure():
        polish.zero_grad(set_to_none=True)
        l = loss(z,b)
        l.backward()
        return l
    polish.step(closure)
    elapsed = time.perf_counter()-start
    net.eval().requires_grad_(False)
    val = np.random.default_rng(85211)
    r = equation(net,interior(8192,val),False).detach()
    ze, te = endpoint(4096,val)
    e = probability(net,ze)-te
    result = dict(seed=seed,params=sum(p.numel() for p in net.parameters()),train_s=elapsed,
                  residual_rms=float(r.square().mean().sqrt()),terminal_rmse=float(e.square().mean().sqrt()),
                  adam_loss=log,lbfgs_iterations=polish.state[next(net.parameters())]["n_iter"])
    return net,result


def predict(net, t, y):
    shape = y.shape[:-1]
    flat = y.reshape(-1,2)
    if t < 1e-8:
        return target(np.sum(y*y,axis=-1))
    out = []
    with torch.no_grad():
        for start in range(0,len(flat),16384):
            x = torch.as_tensor(flat[start:start+16384],dtype=torch.float32)
            out.append(probability(net,torch.cat((torch.full((len(x),1),float(t)), x),1)).numpy())
    return np.concatenate(out).reshape(shape)


def feedback(net,t,y):
    x = torch.as_tensor(y,dtype=torch.float32).requires_grad_()
    val = probability(net,torch.cat((torch.full((len(x),1),float(t)),x),1))
    g, = torch.autograd.grad(val.sum(),x)
    return (-g.detach().numpy() @ U.T).argmax(1)
