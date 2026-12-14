"""Fixed-fixed beam. Causal 41-point reconstruction from four endpoint channels."""
from beam_filter import EI,LENGTH,table,dump
from beam_moving_model import Moving,ROT,M,SD,HIST_SIGN,geometry,moments,ramp
import numpy as np
from scipy.linalg import solve_triangular
from time import perf_counter

GRID = np.linspace(0,LENGTH,41)
TIMES = np.arange(200,1001,50)
HISTORY = np.arange(200,1001,25)
ANCHOR = int(np.where(TIMES==500)[0][0])
NW = (TIMES[-1]+1)*4
NG = len(GRID)
NT = len(TIMES)
MID = NG//2
WT = np.ones(NG)/(NG-1)
WT[[0,-1]] *= .5
SPLITS = {"prior":(27410,32768),"train":(27411,32768),"valid":(27412,4096),
          "test":(27413,4096),"confirm":(27414,16384)}
# Spatial reflection acting on the 13 moment vectors and the output.
SIGN = np.r_[HIST_SIGN,np.ones(NG)]
REV = np.r_[np.arange(65),np.arange(65,65+NG)[::-1]]


def static(x,s,p):
    """All lengths in m, forces as fractions of 72 N, result in mm."""
    a = 1+.75*s
    t = a/LENGTH
    left = (72*p*(1-t)**2*(1+2*t)).sum(1)
    ml = (72*p*LENGTH*t*(1-t)**2).sum(1)
    Z = ml[:,None]*(x*x/2)-left[:,None]*(x**3/6)
    for j in range(3):
        Z += (12*p[:,j,None])*np.maximum(x-a[:,j,None],0.)**3
    return Z*(1000/EI)


def hist_indices(i):
    return np.maximum(0,2*i+np.arange(-12,1))


class Field(Moving):
    def __init__(self,substeps=1):
        super().__init__(substeps=substeps)
        b = self.b
        self.ramps = ramp(np.arange(1000*substeps+1)*.001/substeps)
        self.C = np.zeros((NG,2*M))
        self.C[:,::2] = 1000*b.phi(GRID)*b.tau
        self.C[[0,-1]]=0
        np.testing.assert_allclose(self.C[MID],b.C,atol=1e-13)
        P = np.eye(2*M)
        self.steps = []
        for k in range(1001):
            S = self.H @ P @ self.H.T+self.R
            gain = np.linalg.solve(S,self.H @ P)
            self.steps.append((np.linalg.inv(np.linalg.cholesky(S)).T,gain))
            J = np.eye(2*M)-gain.T @ self.H
            P = b.F @ (J @ P @ J.T+gain.T @ self.R @ gain) @ b.F.T+b.Q
            P = .5*(P+P.T)

    def simulate(self,n,seed,first,prior=False,keep=0):
        """No future data in an update. Simulate raw sensor noise and the actual vibration."""
        a,c = self.tf,self.L
        rng = np.random.default_rng([seed,first,1])
        noise = np.random.default_rng([seed,first,2])
        g,v = rng.normal(size=(2,n,7))
        b = self.b
        physical = np.zeros((n,2*M)) if prior else noise.normal(size=(n,2*M))
        common = np.zeros_like(physical)
        prev = np.zeros((n,M))
        signal = np.empty((n,1001,4),dtype=np.float64)
        hist = np.empty((n,len(HISTORY),5))
        fields = np.empty((n,NT,NG))
        extra = {"obs":np.empty((keep,1001,4)),"loads":np.empty((keep,NT,6)),
                 "common":np.empty((keep,NT,NG))}
        for j,r in enumerate(self.ramps):
            if j:
                ng,nv = rng.normal(size=(2,n,7))
                g,v = (g*a[:,0,0]+v*a[:,0,1]+ng*c[:,0,0],
                       g*a[:,1,0]+v*a[:,1,1]+ng*c[:,1,0]+nv*c[:,1,1])
            s,p = moments(g)
            p *= r
            force = self.load(s,p)
            if j:
                physical = physical @ self.F.T-(force[:,5:]-prev) @ self.J.T
            prev = force[:,5:]
            if j%self.sub:
                continue
            k = j//self.sub
            if k:
                common = common @ b.F.T
                if not prior:
                    physical += noise.normal(size=(n,2*M)) @ b.chol.T
            observed = force[:,:4]+physical @ self.H.T
            if not prior:
                observed += (noise.normal(size=(n,4))*SD[:4]) @ ROT.T
            if keep:
                extra["obs"][:,k] = observed[:keep]
            W,gain = self.steps[k]
            innov = observed-common @ self.H.T
            signal[:,k] = innov @ W
            common += innov @ gain
            if k>=200 and k%25==0:
                hist[:,(k-200)//25] = np.column_stack((p.sum(1),(p*s).sum(1),
                    (p*s*s).sum(1),(p*s**3).sum(1),force[:,4]))
                if k%50==0:
                    i = (k-200)//50
                    shape = static(GRID,s,p)
                    assert abs(shape[:,MID]-force[:,4]).max()<1e-5
                    assert abs(shape[:,[0,-1]]).max()<1e-9
                    shape[:,[0,-1]] = 0
                    fields[:,i] = shape+(physical-common) @ self.C.T
                    if keep:
                        extra["common"][:,i] = common[:keep] @ self.C.T
                        extra["loads"][:,i] = np.column_stack((s,p))[:keep]
        return signal.reshape(n,NW),hist,fields,extra


def prior_fit(m,seed,n):
    """Block Cholesky with chronological ordering. Leading blocks solve each prefix."""
    tic = perf_counter()
    obs = np.empty((n,NW),np.float64)
    hist = np.empty((n,len(HISTORY),5))
    fields = np.empty((n,NT,NG))
    for first in range(0,n,1024):
        sl = slice(first,first+1024)
        obs[sl],hist[sl],fields[sl],_ = m.simulate(1024,seed,first,prior=True)
        if (first+1024)%8192==0:
            print("Prior simulation",first+1024,round(perf_counter()-tic,2),flush=True)
    y = np.concatenate((hist.reshape(n,-1),fields.reshape(n,-1)),1)
    mean = obs.mean(0)
    mean.reshape(-1,4)[:,2:] = 0
    obs -= mean
    offsets,ops = [],[]
    for i,t in enumerate(TIMES):
        target = np.column_stack((hist[:,hist_indices(i)].reshape(n,65),fields[:,i]))
        bias = target.mean(0)
        offsets.append(.5*(bias+bias[REV]*SIGN))
        ops.append(np.zeros(((t+1)*4,65+NG)))
    for sign,j in ((1,0),(-1,2)):
        ind = np.arange(NW).reshape(-1,4)[:,j:j+2].reshape(-1)
        x = obs[:,ind]
        mat = (x.T @ x)/n+np.eye(len(ind))
        L = np.linalg.cholesky(mat)
        corr = (x.T @ (y-y.mean(0)))/n if sign==1 else (x.T @ y)/n
        tmp = solve_triangular(L,corr,lower=True,check_finite=False)
        for i,t in enumerate(TIMES):
            k = (t+1)*2
            js = np.r_[(hist_indices(i)[:,None]*5+np.arange(5)).reshape(-1),
                       len(HISTORY)*5+i*NG+np.arange(NG)]
            v = tmp[:k,js]
            v = .5*(v+sign*v[:,REV]*SIGN)
            ops[i][ind[:k]] = solve_triangular(L[:k,:k].T,v,lower=False,check_finite=False)
        del x
    print("Prior linear calibration",round(perf_counter()-tic,2),flush=True)
    # For the Gaussian mixture, retain the noiseless current moment projection and residual.
    ix = np.r_[60:65,65:65+NG]
    # Use the 500 ms prior to fit branch membership, reused across time.
    cluster = hist[:,hist_indices(ANCHOR)].reshape(n,65)
    return mean,ops,np.array(offsets),obs,fields,cluster


def features(obs,mean,ops,offsets,indices):
    n = len(obs)
    result = np.empty((n,len(indices),65+NG))
    u = obs-mean
    for j,i in enumerate(indices):
        result[:,j] = u[:,:len(ops[i])] @ ops[i]+offsets[i]
    mom = result[:,:,:65].reshape(n,len(indices),13,5)
    return dict(geom=geometry(mom),lin=result[:,:,65:],mom=mom[:,:,-1])


def generate(args):
    m = Field()
    out = args.out
    start = perf_counter()
    mean,ops,offsets,signal,truth,cluster = prior_fit(m,*SPLITS["prior"])
    cal = dict(mean=mean,offsets=offsets)
    cal.update({f"B{i}":op for i,op in enumerate(ops)})
    np.savez(out/"projection.npz",**cal)
    # Only current 5-vector, full output residual and analytic noise cross term needed.
    gmx,gmerr,gmcov = [],[],[]
    for i,t in enumerate(TIMES):
        B = ops[i][:,60:]
        val = signal[:,:len(B)] @ B+offsets[i,60:]
        gmx.append(val[:,:5])
        gmerr.append(truth[:,i]-val[:,5:])
        A = np.column_stack((B[:,:5],-B[:,5:]))
        gmcov.append(A.T @ A)
    np.savez(out/"prior.npz",x=np.stack(gmx,1),res=np.stack(gmerr,1),noise=gmcov,cluster=cluster)
    del signal,truth,cluster,gmx,gmerr
    print("Prior complete",round(perf_counter()-start,1),flush=True)
    for name in ("train","valid","test"):
        sample(m,args.out,name,mean,ops,offsets)


def sample(m,out,name,mean,ops,offsets):
    seed,n = SPLITS[name]
    start = perf_counter()
    # Two queries per training path, the anchor and a uniform time. Evaluation uses all times.
    if name=="train":
        idx = np.column_stack((np.full(n,ANCHOR),np.random.default_rng(27421).integers(0,NT,n)))
    else:
        idx = np.tile(np.arange(NT),(n,1))
    rows = {key:[] for key in ("geom","lin","mom","y")}
    for first in range(0,n,1024):
        sl = slice(first,first+1024)
        w,_,z,extra = m.simulate(1024,seed,first,keep=512 if first==0 and name!="train" else 0)
        if first==0 and name!="train":
            np.savez(out/(name+"_replay.npz"),**extra)
        if name=="train":
            u = w-mean
            result = np.empty((1024,2,65+NG))
            for i,t in enumerate(TIMES):
                a,b = np.nonzero(idx[sl]==i)
                if len(a):
                    result[a,b] = u[a,:len(ops[i])] @ ops[i]+offsets[i]
            mom = result[:,:,:65].reshape(1024,2,13,5)
            d = dict(geom=geometry(mom),lin=result[:,:,65:],mom=mom[:,:,-1])
            d["y"] = z[np.arange(1024)[:,None],idx[sl]]
        else:
            d = features(w,mean,ops,offsets,range(NT))
            d["y"] = z
        for key in rows:
            rows[key].append(d[key])
        if (first+1024)%8192==0:
            print(name,first+1024,round(perf_counter()-start,1),flush=True)
    result = {k:np.concatenate(v) for k,v in rows.items()}
    result["index"] = idx
    assert all(np.isfinite(v).all() for v in result.values())
    # Regenerate locally rather than version large raw arrays.
    np.savez(out/(name+".npz"),**result)
    print(name,"complete",round(perf_counter()-start,1),flush=True)


def projection(src):
    with np.load(src/"projection.npz") as obj:
        return obj["mean"],[obj[f"B{i}"] for i in range(NT)],obj["offsets"]

