"""Matched truncations of the free-free beam. Fixed physical and sensor geometry."""
from beam_stage1 import Beam, write_json, limits, T, R, summary, MPC
from beam_stage2 import fit_value, pack, unpack, metadata, Backup, torch, N
from scipy.linalg import block_diag, expm
from scipy.optimize import brentq
import argparse
import time
import hashlib
import numpy as np
from pathlib import Path


def roots(m):
    return np.array([brentq(lambda z: np.cos(z)-1/np.cosh(z), i*np.pi,(i+1)*np.pi)
                     for i in range(1,m+1)])


def modes(z,y):
    # Evaluate cosh(x) - c*sinh(x) without subtracting the growing exponentials.
    z=z[:,None]
    p=np.exp(-z)
    co,si=np.cos(z),np.sin(z)
    den=1-p*p-2*p*si
    c=(1+p*p-2*p*co)/den
    x=z*np.array(y)
    H=((co-si-p)*np.exp(x-z)+(1-p*(co+si))*np.exp(-x))/den
    return H+np.cos(x)-c*np.sin(x)


class ModalBeam(Beam):
    def __init__(self,d,sub=8):
        assert d%2==0 and 4<=d<=64
        self.d,self.m,self.sig,self.cap,self.N,self.sub,self.h=d,d//2,.36,1.10,N,sub,T/N
        z=roots(self.m)
        self.omega=2.4*(z/z[0])**2
        self.mix=(np.array([1.,-1,-1,1])/2+np.array([1.,-3,3,-1])/np.sqrt(20))/np.sqrt(2)
        self.A=block_diag(*[np.array([[0.,w],[-w,-.09*w]]) for w in self.omega])
        self.b=np.zeros(d)
        self.b[1::2]=modes(z,[.125,.375,.625,.875])@self.mix
        self.sd=self.sig*.85**np.arange(self.m)
        self.sample_scale=np.repeat(np.minimum(1,self.sd/self.sig*np.sqrt(self.omega[1]/self.omega)),2)
        self.sample_scale[:4]=1
        def trans(h):
            fs,ds,ws=[],[],[]
            for j,w in enumerate(self.omega):
                sl=slice(2*j,2*j+2)
                A=self.A[sl,sl]
                F=expm(h*A)
                fs.append(F)
                ds.append(np.linalg.solve(A,(F-np.eye(2))@self.b[sl]))
                # Exact stationary covariance for normalized position and velocity.
                W=(np.eye(2)-F@F.T)*self.sd[j]**2/(.18*w)
                ws.append((W+W.T)*.5)
            return block_diag(*fs),np.concatenate(ds),block_diag(*ws)
        self.F,self.D,self.W=trans(self.h)
        self.Fs,self.Ds,Ws=trans(self.h/sub)
        self.Ls=np.linalg.cholesky(Ws)
        self.C=np.zeros((4,d))
        self.C[:2,::2]=modes(z,[.33,.67]).T/self.omega
        self.C[2:]=-self.C[:2]
        self.Q=np.diag(np.tile([.18,.065],self.m))
        self.G=np.diag(np.tile([.32,.13],self.m))
        self.x0=np.zeros(d)
        self.edges=np.array([limits(k*self.h) for k in range(N+1)])
        self.weights=np.full(N+1,self.h)
        self.weights[[0,-1]]*=.5
        self.K,self.P,self.offset=[],[self.G+.5*self.h*self.Q],[0.]
        for k in reversed(range(N)):
            P=self.P[0]
            K=self.D@P@self.F/(self.h*R+self.D@P@self.D)
            self.K.insert(0,K)
            self.P.insert(0,self.weights[k]*self.Q+self.F.T@P@(self.F-np.outer(self.D,K)))
            self.offset.insert(0,self.offset[0]+.5*np.trace(P@self.W))

    def noise(self,paths,seed):
        # First four components are pathwise identical to Beam at the same seed.
        noise=np.empty((self.N*self.sub,paths,self.d))
        for start in range(0,self.d,4):
            sl=slice(start,start+4)
            a=np.random.default_rng(seed+100003*start).standard_normal((self.N*self.sub,paths,4))
            noise[:,:,sl]=a[:,:,:self.Ls[sl,sl].shape[0]]@self.Ls[sl,sl].T
        return noise


def verify():
    small=Beam(4,.36,1.1,N,8)
    new=ModalBeam(4)
    for k in ['A','b','Fs','Ds','Ls','F','D','W','C','K','P']:
        np.testing.assert_allclose(getattr(new,k),getattr(small,k),rtol=1e-9,atol=1e-11)
    np.testing.assert_allclose(small.noise(4,77),new.noise(4,77),atol=1e-11)
    # High-order modes have unit modal mass and no rigid translation or rotation.
    x,w=np.polynomial.legendre.leggauss(256)
    y=modes(roots(32),(x+1)/2)
    np.testing.assert_allclose((y*w)@y.T/2,np.eye(32),atol=1e-10)
    np.testing.assert_allclose(y@w,0,atol=1e-10)
    np.testing.assert_allclose(y@(x*w),0,atol=1e-10)


def train(args):
    verify()
    args.out.mkdir(exist_ok=False,parents=True)
    meta=dict(**metadata(),settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},runs={})
    write_json(args.out/'meta.json',meta)
    for d in args.dims:
        b=ModalBeam(d)
        for seed in args.seeds:
            torch.manual_seed(seed)
            tic=time.perf_counter()
            net,loss=fit_value(b,seed,args)
            raw=pack(net)
            assert all(np.isfinite(v).all() for v in raw.values())
            label=f'd{d}_s{seed}'
            np.savez_compressed(args.out/(label+'.npz'),**raw)
            sec=time.perf_counter()-tic
            meta['runs'][label]=dict(seconds=sec,loss=loss,parameters=sum(v.size for v in raw.values()))
            write_json(args.out/'meta.json',meta)
            print(label,round(sec,2),flush=True)


def main(argv):
    if argv[:1]==['evaluate']:
        from beam_modes_eval import evaluate
        return evaluate(argv[1:])
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dims',type=int,nargs='+',default=[4,8,16,32,64])
    p.add_argument('--seeds',type=int,nargs='+',default=[113,227,331])
    p.add_argument('--width',type=int,default=80)
    p.add_argument('--iterations',type=int,default=400)
    p.add_argument('--points',type=int,default=6144)
    p.add_argument('--batch',type=int,default=512)
    train(p.parse_args(argv))
