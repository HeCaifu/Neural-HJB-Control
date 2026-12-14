"""Whole-field traditional comparators. No test labels in calibration."""
import numpy as np
from scipy.special import softmax
from time import perf_counter
from beam_field import NT,NG,MID,ANCHOR,TIMES,load,dump,table
from beam_field_model import Field,ROT
from beam_moving_model import HIST_SIGN
from beam_moving_classic import component_ids


def fit_gm(data,i):
    # Same prior partition as moving experiment at the anchor. For other times,
    # cluster the prior projections of the current and previous moments.
    x = data["x"][:,i]
    z = data["res"][:,i]
    if i==ANCHOR:
        h = data["cluster"]
    else:
        h = np.tile(x,(1,13))
        h[:,50:55] = data["x"][:,max(0,i-1)]
    # Legacy helper ignores the last, scalar target column.
    hist = np.vstack((h,h*HIST_SIGN))
    if i==0:
        # The first query has no previous post-ramp moment. Drop the three
        # constant differences rather than divide them by zero in component_ids.
        from sklearn.cluster import MiniBatchKMeans
        a = hist[:,-5:]
        cols = np.column_stack((a[:,1:4]/np.maximum(a[:,:1],.1),a[:,0]))
        cols = (cols-cols.mean(0))/cols.std(0)
        cols[:,-1] *= .25
        ids = MiniBatchKMeans(n_clusters=512,n_init=2,batch_size=4096,random_state=27832,
                   max_iter=70,reassignment_ratio=.001).fit_predict(cols)
    else:
        ids = component_ids(np.column_stack((hist,np.zeros(len(hist)))),512)
    x = np.vstack((x,x*HIST_SIGN[:5]))
    z = np.vstack((z,z[:,::-1]))
    mu,sd = x.mean(0),x.std(0)
    x = (x-mu)/sd
    scale = np.r_[sd,np.ones(NG)]
    noise = data["noise"][i]/np.outer(scale,scale)
    ind = np.argsort(ids)
    groups = np.split(ind,np.flatnonzero(np.diff(ids[ind]))+1)
    params = []
    for ix in groups:
        y,w = x[ix],z[ix]
        a,b = y.mean(0),w.mean(0)
        cov = (y-a).T @ (y-a)/len(ix)+noise[:5,:5]+1e-7*np.eye(5)
        P = np.linalg.inv(cov)
        gain = P @ ((y-a).T @ (w-b)/len(ix)+noise[:5,5:])
        bias = b-a @ gain
        const = np.log(len(ix))-.5*(np.linalg.slogdet(cov)[1]+a @ P @ a)
        params.append((P,P @ a,const,gain,bias))
    P,v,c,g,b = [np.stack(r) for r in zip(*params)]
    return dict(mu=mu,sd=sd,Q=-.5*P.reshape(len(P),-1).T.copy(),v=v.T.copy(),c=c,
                gain=g.reshape(-1,NG),bias=b)


def gm(x,model):
    a = (x-model["mu"])/model["sd"]
    q = (a[:,:,None]*a[:,None,:]).reshape(len(a),-1)
    p = softmax(q @ model["Q"]+a @ model["v"]+model["c"],axis=1)
    return p @ model["bias"]+(p[:,:,None]*a[:,None,:]).reshape(len(a),-1) @ model["gain"]


def enkf(m,w,N,dev,seed):
    """Serial deterministic ensemble Kalman updates. Include current shape at query times only."""
    import torch
    torch.manual_seed(seed)
    def t(a):
        return torch.as_tensor(a,dtype=torch.float32,device=dev)
    tf,L,F,J,C,H = map(t,(m.tf,m.L,m.F.T,m.J.T,m.C.T,m.H.T))
    whites = t(np.stack([s[0] for s in m.steps]))
    gains = t(np.stack([s[1] for s in m.steps]))
    grid,ramps = t(m.signal),t(m.ramps)
    from beam_field_model import static,GRID
    s = np.zeros((m.size+1,3))
    s[:,0] = np.linspace(-1,1,m.size+1)
    p = np.zeros_like(s)
    p[:,0] = 1
    shapes = t(static(GRID,s,p))
    rvar = 4.
    result = []
    for block in t(w).split(max(1,65536//N)):
        B = len(block)
        g,v = torch.randn((2,B,N,7),device=dev)
        order = g[:,:,:3].argsort(dim=-1)
        ix = torch.cat((order,order+3,torch.full_like(order[:,:,:1],6)),2)
        g,v = g.gather(2,ix),v.gather(2,ix)
        state = torch.zeros((B,N,16),device=dev)
        frames = []
        for k in range(1001):
            if k:
                ng,nv = torch.randn((2,B,N,7),device=dev)
                g,v = (g*tf[:,0,0]+v*tf[:,0,1]+ng*L[:,0,0],
                       g*tf[:,1,0]+v*tf[:,1,1]+ng*L[:,1,0]+nv*L[:,1,1])
            s = torch.erf(g[:,:,:3]*.7071067811865476)
            p = -torch.log((.5*torch.erfc(g[:,:,3:6]*.7071067811865476)).clamp_min(1e-30))
            p = p/p.sum(-1,keepdim=True).clamp_min(1e-12)*torch.exp(.10*g[:,:,6:]-.005)*ramps[k]
            ix = (s+1)*(m.size/2)
            i = ix.long().clamp_max(m.size-1)
            q = (ix-i)*p
            load = (grid[i]*(p-q).unsqueeze(-1)+grid[i+1]*q.unsqueeze(-1)).sum(2)
            z = load[:,:,5:] @ J
            state = state-z
            diff = load[:,:,:4]+state @ H
            meas = diff @ whites[k]
            state = state-diff @ gains[k]
            query = k>=200 and k%50==0
            parts = [g,v,state @ F+z]
            if query:
                lift = (shapes[i]*(p-q).unsqueeze(-1)+shapes[i+1]*q.unsqueeze(-1)).sum(2)
                parts.append(state @ C+lift)
            joint = torch.cat(parts+[meas],dim=2)
            for j in range(4):
                y = joint[:,:,j-4]
                mean = y.mean(1,keepdim=True)
                a = y-mean
                inv = 1/(rvar+a.square().sum(1,keepdim=True)/(N-1))
                gain = (a[:,None,:] @ joint)*(inv/(N-1))[:,None,:]
                innovation = block[:,k,j:j+1]-mean-a/(1+torch.sqrt(rvar*inv))
                joint = joint+innovation[:,:,None]*gain
            g,v,state = joint[:,:,:7].clamp(-4,4),joint[:,:,7:14].clamp(-4,4),joint[:,:,14:30]
            if query:
                frames.append(joint[:,:,30:30+NG].mean(1))
        result.append(torch.stack(frames,dim=1).cpu().numpy())
    return np.concatenate(result)


def run(args):
    if args.stage=="mixture":
        prior = load(args.data/"prior.npz")
        start = perf_counter()
        for i,k in enumerate(TIMES):
            m = fit_gm(prior,i)
            np.savez_compressed(args.out/f"gm_{i}.npz",**m)
            print(k,len(m["c"]),round(perf_counter()-start,1),flush=True)
        return
    import torch
    torch.set_num_threads(1)
    m = Field()
    obs = load(args.confirm/"confirm_replay.npz",["obs"])["obs"]
    state = np.zeros((len(obs),16))
    w = []
    for k,(W,gain) in enumerate(m.steps):
        if k:
            state = state @ m.b.F.T
        dy = obs[:,k]-state @ m.H.T
        w.append(dy @ W)
        state += dy @ gain
    w = np.stack(w,axis=1)
    out = {}
    for n in (256,1024):
        start = perf_counter()
        val = enkf(m,w,n,args.device,27440+n)
        assert np.isfinite(val).all()
        val[:,:,[0,-1]] = 0
        out["ens"+str(n)] = val
        print(n,round(perf_counter()-start,2),flush=True)
        np.savez_compressed(args.out/"ensemble.npz",**out)
    dump(args.out/"ensemble.json",dict(variance=4.,clip=4.,seeds=[27696,28464],paths=len(obs)))

