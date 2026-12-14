"""固定控制周期下的半拉格朗日网格与独立六维受扰闭环。"""
import time
import numpy as np
from scipy.ndimage import convolve1d, map_coordinates
from scipy.special import ndtr
import sleeve_hjb as m

PATH_SEED = 93204
DOMAIN = 2.5
SPACING = [0.02,0.01,0.005]


def weights(s):
    """标准差为 s 个网格单元的正态核对线性帽函数精确积分。"""
    if s<1e-10:
        return np.ones(1)
    k=np.arange(-int(np.ceil(8*s))-1,int(np.ceil(8*s))+2)
    phi=lambda a:np.exp(-.5*(a/s)**2)/np.sqrt(2*np.pi)
    # [k-1,k] 上帽函数为 x-(k-1)，高斯一阶矩是 s*(phi(k-1)-phi(k))。
    u=(1-k)*(ndtr(k/s)-ndtr((k-1)/s))+s*(phi(k-1)-phi(k))
    w=np.maximum(0,u+u[::-1])
    w=w/w.sum()
    # 线性插值相当于随机舍入，附加方差在 [0,1/4] 网格单位之间。
    assert -1e-8 < np.dot(w,k*k) - s*s < .25+1e-8
    return w


def interp(a,y,dx):
    return map_coordinates(a,((y+DOMAIN)/dx).T,order=1,mode="constant",cval=0,prefilter=False)


def shift_max(a,delta,dx):
    n=len(a)
    pad=int(np.ceil(delta*m.SPEED/dx))+2
    b=np.pad(a,pad)
    best=a.copy()
    for u in m.U[1:]:
        off=pad-delta*u/dx
        i,j=np.floor(off).astype(int)
        f,g=off-[i,j]
        shifted=(1-f)*((1-g)*b[i:i+n,j:j+n]+g*b[i:i+n,j+1:j+n+1])
        shifted+=f*((1-g)*b[i+1:i+n+1,j:j+n]+g*b[i+1:i+n+1,j+1:j+n+1])
        np.maximum(best,shifted,out=best)
    return best


def grid(n,dx,y0):
    start=time.perf_counter()
    h=1/n
    a=np.linspace(-DOMAIN,DOMAIN,round(2*DOMAIN/dx)+1)
    v=m.target(a[:,None]**2+a[None,:]**2)
    tables=[]
    for k in range(1,n+1):
        t=k*h
        std=np.sqrt(m.integrated_noise(t)-m.integrated_noise(t-h))
        g=v
        for j in (0,1):
            g=convolve1d(g,weights(std[j]/dx),axis=j,mode="constant",cval=0)
        tables.append(g.astype(np.float32))
        v=shift_max(g,m.move(t,h),dx)
    return tables,dict(dx=dx,initial_value=interp(v,y0,dx).mean(),s=time.perf_counter()-start)


def grid_action(tab,y,t,h,dx):
    g=y[:,None,:]-m.move(t,h)*m.U
    return interp(tab,g.reshape(-1,2),dx).reshape(len(y),-1).argmax(1)


def one_step(net,y,t,h):
    yplus=y[:,None,:]-m.move(t,h)*m.U
    std=np.sqrt(m.integrated_noise(t)-m.integrated_noise(t-h))
    values=np.zeros(yplus.shape[:2])
    for i,wi in zip([-np.sqrt(3),0.,np.sqrt(3)],[1/6,2/3,1/6]):
        for j,wj in zip([-np.sqrt(3),0.,np.sqrt(3)],[1/6,2/3,1/6]):
            values+=wi*wj*m.predict(net,t-h,yplus+std*np.array([i,j]))
    return values.argmax(1)


def samples(n,b):
    """精确联合采样每段的手部位移与末速度，避免独立生成两种噪声。"""
    rng=np.random.default_rng(PATH_SEED)
    angle=rng.uniform(-np.pi,np.pi,b)
    e0=rng.uniform(.3,1.3,(b,1))*np.stack((np.cos(angle),np.sin(angle)),1)
    v0=rng.uniform(-.5,.5,(b,2))
    final_error=rng.normal(size=(b,2))*m.SD
    h=1/n
    vi=m.integrated_noise(h)
    vv=m.SIG**2*(-np.expm1(-2*m.K*h))/(2*m.K)
    cv=.5*(m.SIG*m.F(h))**2
    z=rng.standard_normal((2,n,b,2))
    dw=z[0]*np.sqrt(vv)
    di=dw*cv/vv+z[1]*np.sqrt(vi-cv**2/vv)
    return e0,v0,final_error,dw,di


def rollout(n,draw,control):
    e,v,eps,dw,di=draw
    w=np.zeros_like(e)
    h=1/n
    outside=np.zeros(len(v),dtype=bool)
    total_dist=np.zeros(len(v))
    sample=[]
    for i in range(n):
        t=(n-i)*h
        y=e+m.F(t)*v-m.G(t)*w
        outside |= np.max(np.abs(y),1)>DOMAIN
        idx=control(y,t,i)
        u=m.U[idx]
        sample.append([*e[0],*v[0],*w[0],*y[0],int(idx[0])])
        ds=m.G(h)*w+(h-m.G(h))*u
        total_dist+=np.linalg.norm(ds,axis=1)
        hand=m.F(h)*v+di[i]
        e=e+hand-ds
        v=np.exp(-m.K*h)*v+dw[i]
        w=np.exp(-h/m.LAG)*w+m.G(h)/m.LAG*u
        # 与二维化简逐路径核对，排除速度和滞后系数的符号或时刻错误。
        future=e+m.F(t-h)*v-m.G(t-h)*w
        expected=y-m.move(t,h)*u+di[i]+m.F(t-h)*dw[i]
        assert np.max(abs(expected-future))<2e-12
    radial=np.linalg.norm(e+eps,axis=1)
    prob=m.target(np.sum(e*e,1))
    hits=(radial<=m.R).astype(float)
    return hits,prob,dict(hits=int(hits.sum()),rate=hits.mean(),conditional=prob.mean(),
        median_mm=np.median(radial)*100,p95_mm=np.percentile(radial,95)*100,
        mean_chord_mm=100*total_dist.mean(),outside=int(outside.sum()),
        first_path=sample,first_end_mm=(100*(e[0]+eps[0])).tolist())


def paired(d):
    return [float(d.mean()),float(1.96*d.std(ddof=1)/np.sqrt(len(d)))]


def evaluate(nets,n,b):
    draw=samples(n,b)
    e,v=draw[:2]
    y0=e+m.F(1.)*v
    h=1/n
    out=dict(paths=b,n=n,test_seed=PATH_SEED,methods={},grids=[],paired={},initial_nn={})
    methods=out["methods"]
    outcomes={}
    def run(name,fn):
        tic=time.perf_counter()
        a,p,methods[name]=rollout(n,draw,fn)
        methods[name]["batch_rollout_s"]=time.perf_counter()-tic
        outcomes[name]=(a,p)
        print(name,methods[name]['rate'],methods[name]['conditional'],flush=True)
    for dx in SPACING:
        tables,info=grid(n,dx,y0)
        out["grids"].append(info)
        run(f"grid{dx}",lambda y,t,i:grid_action(tables[n-i-1],y,t,h,dx))
        del tables
    run("predict",lambda y,t,i:((y[:,None,:]-m.move(t,h)*m.U)**2).sum(2).argmin(1))
    for seed,net in nets.items():
        out["initial_nn"][seed]=float(m.predict(net,1.,y0).mean())
        run(f"grad{seed}",lambda y,t,i:m.feedback(net,t,y))
        run(f"look{seed}",lambda y,t,i:one_step(net,y,t,h))
    ref=f"grid{SPACING[-1]}"
    for name,(a,p) in outcomes.items():
        for other in [ref,"predict", "grad"+name[4:] if name.startswith("look") else ref]:
            ah,ph=outcomes[other]
            out["paired"][f"{name}-{other}"]=dict(binary=paired(a-ah),conditional=paired(p-ph))
    return out
