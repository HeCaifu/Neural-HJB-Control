"""Dynamic contact load simulation and causal vibration-only Kalman whitening."""
from beam_filter import LENGTH, MU, equilibrium, table, dump
from beam_filter_dynamic import Beam, DT, M, SCORE, SD, START
import numpy as np
from scipy.special import ndtr
from scipy.linalg import expm
from numpy.polynomial.legendre import leggauss
from time import perf_counter

K = SCORE+1
TIMES = np.arange(START,K,25)
ROT = np.array([[1.,1.,0.,0.],[0.,0.,1.,1.],[1.,-1.,0.,0.],[0.,0.,1.,-1.]])/np.sqrt(2.)
RATES = np.array([5.]*3+[10.]*3+[8.])
SIG = .10
HIST_SIGN = np.tile([1,-1,1,-1,1],len(TIMES))
NO = K*4
SPLITS = dict(prior=(27310,32768),train=(27311,32768),valid=(27312,4096),
              test=(27313,4096),fresh=(27314,16384))


def process(rates,dt):
    # Normalized position and velocity. Exact transition of a critically damped oscillator.
    F = np.stack([expm(dt*r*np.array([[0.,1.],[-1.,-2.]])) for r in rates])
    L = np.linalg.cholesky(np.eye(2)-F @ F.transpose(0,2,1))
    return F,L


def ramp(t):
    u = np.minimum(1.,t/.2)
    return u**3*(10-15*u+6*u*u)


def moments(g):
    s = 2*ndtr(g[:,:3])-1
    w = -np.log(ndtr(-g[:,3:6]))
    total = np.exp(SIG*g[:,6]-.5*SIG**2)
    p = w*(total/w.sum(1))[:,None]
    return s,p


def geometry(h):
    # Estimated force moments and two representative deflections minus the static linear prediction.
    a,b,c,d,e = np.moveaxis(h,-1,0)
    f = np.maximum(a,.2)
    u = np.clip(b/f,-.9999,.9999)
    v = np.clip(c/f,u*u+1e-7,1-1e-7)
    t = np.clip(d/f,-v+(u+v)**2/(1+u),v-(u-v)**2/(1-u))
    var = v-u*u
    skew = (t-3*u*v+2*u**3)/var
    delta = np.sqrt(skew**2+4*var)
    x,z = u+(skew-delta)/2,u+(skew+delta)/2
    y = np.clip((u-t)/(1-v),-1,1)
    def sag(s):
        return 20-33.75*s*s+16.875*abs(s)**3
    low = f*((z-u)*sag(x)+(u-x)*sag(z))/delta
    high = f*(sag(1)+(1-v)/np.maximum(1-y*y,1e-12)*(sag(y)-sag(1)))
    return np.stack((a,u,v,t,low-e,high-e),-1)


class Moving:
    def __init__(self,rates=RATES,substeps=1):
        self.b = b = Beam()
        self.sub = substeps
        dt = DT/substeps
        self.rates = rates
        self.tf,self.L = process(rates,dt)
        self.F = expm(dt*b.A)
        # State = displacement relative to instantaneous modal equilibrium, absolute velocity.
        self.J = np.linalg.solve(b.A,self.F-np.eye(2*M))[:,::2]/dt
        self.H = H = ROT @ b.H[:4]
        self.R = R = ROT @ np.diag(SD[:4]**2) @ ROT.T
        P = np.eye(2*M)
        self.steps = []
        for k in range(K):
            S = H @ P @ H.T+R
            white = np.linalg.inv(np.linalg.cholesky(S)).T
            gain = np.linalg.solve(S,H @ P)
            # symmetric and antisymmetric observation channels remain separated
            assert np.max(abs(white[:2,2:]))<1e-10
            self.steps.append((white,gain))
            J = np.eye(2*M)-gain.T @ H
            post = J @ P @ J.T+gain.T @ R @ gain
            P = b.F @ post @ b.F.T+b.Q
            P = (P+P.T)/2
        self.var = float(b.C @ post @ b.C)
        self.size = 32768
        u = np.linspace(-1,1,self.size+1)
        t = .5+.375*u
        self.signal = np.column_stack((72*(1-t)**2*(1+2*t),72*t**2*(3-2*t),
                             144*t*(1-t)**2,144*t**2*(1-t),
                             20-33.75*u*u+16.875*abs(u)**3,
                             b.phi(1+.75*u)*72/(MU*LENGTH*b.w**2*b.tau)))
        self.signal[:,:4] = self.signal[:,:4] @ ROT.T
        self.ramps = ramp(np.arange(SCORE*substeps+1)*dt)
        self.nodes = {int(k):i for i,k in enumerate(TIMES)}

    def load(self,s,p):
        idx = (s+1)*(self.size/2)
        i = np.minimum(idx.astype(np.int32),self.size-1)
        v = (idx-i)*p
        # Linear interpolation on contact coordinate, weighted by the three forces.
        out = np.zeros((len(s),M+5))
        for j in range(3):
            out += self.signal[i[:,j]]*(p[:,j]-v[:,j])[:,None]+self.signal[i[:,j]+1]*v[:,j,None]
        return out

    def batch(self,n,rng,save=False):
        a,c = self.tf,self.L
        latent = rng.normal(size=(2,n,7))
        g,v = latent
        state = np.zeros((n,2*M))
        prev = np.zeros((n,M))
        signal = np.empty((n,K,4),np.float32)
        hist = np.empty((n,len(TIMES),5))
        trace = []
        for step,r in enumerate(self.ramps):
            if step:
                ng,nv = rng.normal(size=(2,n,7))
                g,v = (g*a[:,0,0]+v*a[:,0,1]+ng*c[:,0,0],
                       g*a[:,1,0]+v*a[:,1,1]+ng*c[:,1,0]+nv*c[:,1,1])
            s,p = moments(g)
            p *= r
            load = self.load(s,p)
            if step:
                state = state @ self.F.T-(load[:,5:]-prev) @ self.J.T
            prev = load[:,5:]
            if save:
                trace.append(np.column_stack((s,p))[:32])
            if step%self.sub:
                continue
            k = step//self.sub
            white,gain = self.steps[k]
            diff = load[:,:4]+state @ self.H.T
            signal[:,k] = diff @ white
            state -= diff @ gain
            if k in self.nodes:
                hist[:,self.nodes[k]] = np.column_stack((p.sum(1),(p*s).sum(1),
                              (p*s*s).sum(1),(p*s**3).sum(1),load[:,4]))
        z = load[:,4]+state @ self.b.C
        return signal.reshape(n,-1),np.column_stack((hist.reshape(n,-1),z)),np.array(trace)

    def direct(self,trace,noise_seed):
        # Independent physical rollout, measured endpoints, additive vibration and sensor noise.
        n = trace.shape[1]
        rng = np.random.default_rng(noise_seed)
        b = self.b
        q = rng.normal(size=(n,2*M))
        prev = np.zeros((n,M))
        obs = []
        for k,row in enumerate(trace):
            s,p = row[:,:3],row[:,3:]
            load = self.load(s,p)
            if k:
                q = q @ b.F.T-(load[:,5:]-prev) @ self.J.T+rng.normal(size=q.shape) @ b.chol.T
            prev = load[:,5:]
            obs.append(load[:,:4]+q @ self.H.T+rng.normal(size=(n,4)) @ np.linalg.cholesky(self.R).T)
        return np.stack(obs,1),load[:,4]+q @ b.C

    def whiten(self,obs):
        state = np.zeros((len(obs),2*M))
        channels = []
        for k,(white,gain) in enumerate(self.steps):
            if k:
                state = state @ self.b.F.T
            diff = obs[:,k]-state @ self.H.T
            channels.append(diff @ white)
            state += diff @ gain
        return np.stack(channels,1).reshape(len(obs),-1),state @ self.b.C


def simulate(m,n,seed):
    # Split paths into independent blocks with reproducible load and noise streams.
    w = np.empty((n,NO),np.float32)
    h = np.empty((n,len(HIST_SIGN)+1))
    for i in range(0,n,1024):
        j = min(n,i+1024)
        data,target,_ = m.batch(j-i,np.random.default_rng([seed,i]))
        w[i:j],h[i:j] = data,target
    return w,h


def calibration(w,h):
    # Separate parity blocks so reflected observations have exactly the same prior mass.
    mean = w.mean(0,dtype=float)
    outmean = h.mean(0)
    outsign = np.r_[HIST_SIGN,1]
    fitted = []
    for parity,j in [(1,0),(-1,2)]:
        idx = np.arange(NO).reshape(K,4)[:,j:j+2].reshape(-1)
        if parity<0:
            mean[idx]=0.
            outmean[outsign<0]=0.
        x = w[:,idx].astype(float)-mean[idx]
        cov = (x.T @ x)/len(w)
        value,u = np.linalg.eigh(cov)
        value = np.maximum(value,0.)
        A = np.zeros((NO,len(value)))
        A[idx] = u/np.sqrt(1+value)
        cross = (x.T @ (h-outmean))/len(w)
        beta = A[idx].T @ cross
        beta[:,outsign!=parity] = 0
        fitted.append((value,A,beta,parity*np.ones_like(value)))
    ev = np.concatenate([f[0] for f in fitted])
    order = np.argsort(-ev)
    T = np.column_stack([f[1] for f in fitted])[:,order]
    coef = np.vstack([f[2] for f in fitted])[order]
    signs = np.concatenate([f[3] for f in fitted])[order]
    return dict(mean=mean,outmean=outmean,snr=ev[order],T=T[:,:128],B=T @ coef,
                beta=coef[:128],signs=signs[:128])


def observables(w,fit):
    z = w-fit["mean"]
    linear = z @ fit["B"]+fit["outmean"]
    hist = linear[:,:-1].reshape(len(w),len(TIMES),5)
    return dict(pc=z @ fit["T"],lin=linear[:,-1],geom=geometry(hist),mom=hist)


def generate(m,args):
    t0 = perf_counter()
    w,h = simulate(m,*reversed(SPLITS["prior"]))
    fit = calibration(w,h)
    np.savez_compressed(args.out/"calibration.npz",**fit)
    ev = fit["snr"]
    print("Prior seconds, SNR > 1 / > 0.01, effective dimension",perf_counter()-t0,
          (ev>1).sum(),(ev>.01).sum(),np.sum(ev/(1+ev)),flush=True)
    del w,h
    for name,(seed,n) in list(SPLITS.items())[1:]:
        tic = perf_counter()
        w,h = simulate(m,n,seed)
        if name=="test":
            # Keep only a small validation slice for exact single-history timing.
            np.savez_compressed(args.out/"signals.npz",w=w[:512],h=h[:512])
        rng = np.random.default_rng(seed+10000)
        obs = w.astype(float)+rng.normal(size=w.shape)
        y = h[:,-1]+np.sqrt(m.var)*rng.normal(size=n)
        fields = observables(obs,fit)
        # Only these fields and the scalar label are supplied to regressors.
        np.savez_compressed(args.out/(name+".npz"),**fields,y=y)
        print(name,n,"seconds",round(perf_counter()-tic,2),"KF",np.mean((fields["lin"]-y)**2)**.5,flush=True)
        del w,h,obs
    dump(args.out/"dimension.json",dict(snr_above1=int((ev>1).sum()),snr_above01=int((ev>.01).sum()),
        effective=float(np.sum(ev/(1+ev))),first_snr=ev[:128],variance=m.var,seconds=perf_counter()-t0))

