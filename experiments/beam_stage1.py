"""Phase 1: reduced free-free beam, paired stochastic closed-loop comparisons."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import block_diag, expm
from scipy.special import ndtr


T = 2.4
R = .12
PENALTY = 48.
SIGMAS = [.18, .36, .60]
CAPS = [.35, 1.10]


def shapes(y, m):
    z = np.array([4.730040744862704, 7.853204624095838])[:m, None]
    x = z * np.array(y)
    c = (np.cosh(z)-np.cos(z))/(np.sinh(z)-np.sin(z))
    return np.cosh(x)+np.cos(x)-c*(np.sinh(x)+np.sin(x))


def limits(t):
    # Two local upper and two local lower clearances, mirrored in sign by C.
    u = np.exp(-.5*((t-.95)/.34)**2)
    v = np.exp(-.5*((t-1.70)/.32)**2)
    return np.array([.235-.180*u, .235-.124*u, .240-.100*v, .240-.165*v])


def transition(A, b, diffusion, h):
    d = len(A)
    F = expm(A*h)
    D = np.linalg.solve(A, (F-np.eye(d))@b)
    Z = np.zeros_like(A)
    W = expm(h*np.block([[A, diffusion], [Z, -A.T]]))[:d, d:]@F.T
    return F, D, (W+W.T)/2


class Beam:
    def __init__(self, d, sigma, cap, steps, sub):
        self.d, self.m, self.sig, self.cap = d, d//2, sigma, cap
        self.N, self.sub, self.h = steps, sub, T/steps
        z = np.array([4.730040744862704, 7.853204624095838])[:self.m]
        self.omega = 2.4*(z/z[0])**2
        self.mix = (np.array([1.,-1,-1,1])/2+np.array([1.,-3,3,-1])/np.sqrt(20))/np.sqrt(2)
        assert np.allclose(self.mix@np.array([[1]*4,[1,3,5,7]]).T, 0)
        self.A = block_diag(*[np.array([[0., w],[-w,-.09*w]]) for w in self.omega])
        self.b = np.zeros(d)
        self.b[1::2] = shapes([.125,.375,.625,.875],self.m)@self.mix
        self.sd = sigma*np.array([1.,.85])[:self.m]
        diff = np.zeros(d)
        diff[1::2] = self.sd**2
        self.F,self.D,self.W = transition(self.A,self.b,np.diag(diff),self.h)
        self.Fs,self.Ds,Ws = transition(self.A,self.b,np.diag(diff),self.h/sub)
        self.Ls = np.linalg.cholesky(Ws)
        self.C = np.zeros((4,d))
        self.C[:2,::2] = shapes([.33,.67],self.m).T/self.omega
        self.C[2:] = -self.C[:2]
        self.Q = np.diag(np.tile([.18,.065], self.m))
        self.G = np.diag(np.tile([.32,.13], self.m))
        self.x0 = np.zeros(d)
        self.edges = np.array([limits(k*self.h) for k in range(steps+1)])
        self.weights = np.full(steps+1,self.h)
        self.weights[[0,-1]] *= .5
        self.K, self.P, self.offset = [], [self.G+.5*self.h*self.Q], [0.]
        for k in reversed(range(steps)):
            P = self.P[0]
            K = self.D@P@self.F/(self.h*R+self.D@P@self.D)
            self.K.insert(0,K)
            self.P.insert(0,self.weights[k]*self.Q+self.F.T@P@(self.F-np.outer(self.D,K)))
            self.offset.insert(0,self.offset[0]+.5*np.trace(P@self.W))

    def info(self):
        return {k:np.asarray(v).tolist() for k,v in vars(self).items()}

    def noise(self, paths, seed):
        # Same mode-one Brownian samples in 2D and 4D and across noise scales.
        z = np.random.default_rng(seed).standard_normal((self.N*self.sub,paths,4))
        return z[:,:,:self.d]@self.Ls.T

    def state_cost(self,x,t):
        excess = (x@self.C.T-limits(t)).clip(min=0)
        q = .5*np.sum((x@self.Q)*x,axis=-1)
        p = PENALTY*np.sum(excess**2,axis=-1)
        return q,p,excess.max(axis=-1)

    def simulate(self, noise, controller):
        p = noise.shape[1]
        x = np.tile(self.x0,(p,1))
        cost, fine, effort, sat, over, hit_node = np.zeros((6,p))
        states,actions = [],[]
        nodal_pen, nodal_q = np.zeros((2,p))
        for i in range(self.N*self.sub+1):
            q,l,excess = self.state_cost(x,i*self.h/self.sub)
            w = .5 if i in (0,self.N*self.sub) else 1.
            fine += (q+l)*self.h/self.sub*w
            over = np.maximum(over,excess)
            if i%self.sub==0:
                k = i//self.sub
                nodal_q += q*self.weights[k]
                nodal_pen += l*self.weights[k]
                hit_node = np.maximum(hit_node,excess)
                if k==self.N:
                    break
                states.append(x)
                u = controller(k,x)
                assert u.shape==(p,) and np.isfinite(u).all() and abs(u).max()<=self.cap+1e-6
                effort += self.h*R/2*u**2
                sat += (abs(u)>=self.cap-1e-6)/self.N
                actions.append(u)
            x = x@self.Fs.T+u[:,None]*self.Ds+noise[i]
        terminal = .5*((x@self.G)*x).sum(1)
        cost = nodal_q+nodal_pen+effort+terminal
        return dict(cost=cost, fine=fine+effort+terminal, hit=(over>0).astype(float),
                    node_hit=(hit_node>0).astype(float), peak=over, effort=effort, sat=sat,
                    penalty=nodal_pen,quad=nodal_q,terminal=terminal,
                    states=np.stack(states),actions=np.stack(actions))


def condensed(b, k):
    """Exact open-loop Gaussian marginal means/covariances. u enters linearly."""
    n = b.N-k
    H = b.h*R*np.eye(n)
    L = np.zeros((b.d,n))
    O = np.eye(b.d)
    S = np.zeros_like(b.F)
    M = np.zeros((b.d,n))
    cx,cu,sd = [],[],[]
    for j in range(n):
        O = b.F@O
        M = b.F@M
        M[:,j] = b.D
        S = b.F@S@b.F.T+b.W
        Q = b.Q*b.weights[k+j+1]
        if j==n-1:
            Q = Q+b.G
        H += M.T@Q@M
        L += O.T@Q@M
        cx.append(b.C@O)
        cu.append(b.C@M)
        sd.extend(np.sqrt(np.diag(b.C@S@b.C.T)))
    Z = np.vstack(cu)
    weights = 2*PENALTY*b.weights[k+1:].repeat(4)
    return H,L,np.vstack(cx),Z,np.array(sd),weights,b.edges[k+1:].ravel()


def expected_positive(y,sd):
    z = y/sd
    return y*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)


class MPC:
    """Convex optimization with a box and an a posteriori gap via strong convexity."""
    def __init__(self,b,stochastic):
        self.b,self.stochastic = b,stochastic
        self.last,self.stats = None,[]

    def __call__(self,k,x):
        b = self.b
        H,L,C,Z,sd,w,margin = condensed(b,k)
        n = len(H)
        f = x@L
        m = x@C.T-margin
        ZW = Z*w[:,None]
        lip = np.linalg.eigvalsh(H+Z.T@ZW)[-1]
        mu = b.h*R
        momentum = (np.sqrt(lip)-np.sqrt(mu))/(np.sqrt(lip)+np.sqrt(mu))
        def grad(v, idx):
            y = m[idx]+v@Z.T
            g = expected_positive(y,sd) if self.stochastic else y.clip(min=0)
            return v@H+f[idx]+g@ZW
        def clip(v):
            return np.clip(v,-b.cap,b.cap)
        u = np.zeros((len(x),n)) if k==0 else self.last[:,1:].copy()
        sol = np.empty_like(u)
        y = u
        ids = np.arange(len(u))
        gaps = np.empty(len(u))
        for it in range(1,501):
            new = clip(y-grad(y,ids)/lip)
            y = new+momentum*(new-u)
            u = new
            if it%10==0:
                g = grad(u,ids)
                step = clip(u-g/mu)-u
                gap = -(step*(g+.5*mu*step)).sum(1)
                done = (gap<1e-9) | (it==500)
                sol[ids[done]] = u[done]
                gaps[ids[done]] = gap[done]
                if done.all():
                    break
                ids,y,u = ids[~done],y[~done],u[~done]
        self.stats.append(dict(it=it,max_gap=float(gaps.max()),mean_gap=float(gaps.mean())))
        self.last = sol
        return sol[:,0]


def summary(raw):
    return {k:float(v.mean()) for k,v in raw.items() if v.ndim==1}


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')


def main(argv):
    if argv[:1]==['check']:
        from beam_validate import main as validate
        return validate(argv[1:])
    if argv[:1]==['report']:
        from beam_report import main as report
        return report(argv[1:])
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['mpc','grid'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dims',type=int,nargs='+',default=[2,4],choices=[2,4])
    p.add_argument('--sigmas',type=float,nargs='+',default=SIGMAS)
    p.add_argument('--caps',type=float,nargs='+',default=CAPS)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--sub',type=int,default=8)
    p.add_argument('--seed',type=int,default=637219)
    p.add_argument('--paths',type=int,default=4096)
    p.add_argument('--pool',type=int,help='Retain first paths from a larger common noise pool')
    p.add_argument('--sizes',type=int,nargs='+')
    p.add_argument('--gh',type=int,default=7)
    p.add_argument('--na',type=int,default=25)
    p.add_argument('--radius',type=float,default=4.5)
    p.add_argument('--device',default='cuda')
    args = p.parse_args(argv)
    if args.pool and args.pool<args.paths:
        p.error('pool must cover all paths')
    if args.na<3 or args.na%2==0 or (args.sizes and any(n<5 or n%2==0 for n in args.sizes)):
        p.error('odd action and state grids required')
    args.out.mkdir(parents=True,exist_ok=False)
    meta = dict(command=subprocess.list2cmdline([sys.executable,*sys.argv]),
                os=platform.platform(),cpu=platform.processor(),python=sys.version,
                numpy=np.__version__,scipy=scipy.__version__,seed=args.seed,
                source={x.name:hashlib.sha256(x.read_bytes()).hexdigest()
                        for x in Path(__file__).parent.glob('beam_*.py')},
                paths=args.paths,pool=args.pool or args.paths,sub=args.sub,T=T,R=R,penalty=PENALTY,steps=args.steps,
                gh=args.gh,na=args.na,radius=args.radius)
    if args.mode!='mpc':
        from beam_grid import solve,device_info
        meta.update(device_info(args.device))
    write_json(args.out/'run.json',meta)
    start = time.perf_counter()
    for d in args.dims:
        for sig in args.sigmas:
            for cap in args.caps:
                b = Beam(d,sig,cap,args.steps,args.sub)
                name = f'd{d}_s{sig:g}_c{cap:g}'
                path = args.out/name
                path.mkdir()
                noise = b.noise(args.pool or args.paths,args.seed)[:,:args.paths]
                info = b.info()
                info['noise_hash'] = hashlib.sha256(noise.tobytes()).hexdigest()
                write_json(path/'model.json',info)
                if args.mode=='mpc':
                    methods = ['lqr','det','gauss']
                else:
                    methods = args.sizes or ([49,97,193] if d==2 else [17,25,33])
                for method in methods:
                    t = time.perf_counter()
                    extra = {}
                    if args.mode=='mpc':
                        if method=='lqr':
                            ctrl = lambda k,x: np.clip(-x@b.K[k],-b.cap,b.cap)
                        else:
                            ctrl = MPC(b,method=='gauss')
                        data = b.simulate(noise,ctrl)
                        if method!='lqr':
                            extra['solver'] = ctrl.stats
                    else:
                        data,extra = solve(b,noise,method,args)
                    row = dict(**summary(data),**extra,elapsed=time.perf_counter()-t)
                    np.savez_compressed(path/f'{method}.npz',**{k:v for k,v in data.items() if v.ndim==1})
                    write_json(path/f'{method}.json',row)
                    print(name,method,round(row['cost'],7),round(row['hit'],5),
                          round(row['elapsed'],2),round(time.perf_counter()-start,2),flush=True)
    write_json(args.out/'timing.json',dict(elapsed=time.perf_counter()-start))
