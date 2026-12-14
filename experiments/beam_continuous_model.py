"""Continuous three-point loads. Linear whitening of the 501 observations, no future data."""
import copy
from beam_filter import equilibrium, EI, MU, LENGTH, dump, table
from beam_filter_dynamic import Beam, SCORE, M, SD, prepare, evaluate, simulate, softmax
import numpy as np
from numpy.polynomial.legendre import leggauss

K = SCORE+1
D = 3+M
TEST, TRAIN, VALID, FRESH = 27114, 27211, 27212, 27213


def points(b,s):
    """Unit profile for a single 72 N force. s=(position-1)/.75."""
    t = .5+.375*s
    sag = 72000/EI*(t*(1-t)**2-(1-t)**2*(1+2*t)/6+np.maximum(1-2*t,0)**3/6)
    return np.concatenate((np.stack([s,s*s,s**3],-1),b.phi(1+.75*s),sag[...,None]),-1)


def profile(b,s,p):
    return np.sum(points(b,s)*p[...,None],axis=-2)


def draw(b,rng,n):
    s = rng.uniform(-1,1,(n,3))
    p = rng.dirichlet(np.ones(3),n)
    return profile(b,s,p),s,p


def operators(b):
    # Constant, three static moments, eight modal forces and exact static deflection.
    a = copy.copy(b)
    size = D+2
    a.base = np.zeros((size,5))
    s = np.linspace(-1,1,4)
    ends = np.stack([equilibrium([(1+.75*v,72)])[:4] for v in s])
    a.base[:4,:4] = np.linalg.solve(np.vander(s,4,increasing=True),ends)
    a.b = np.zeros((size,M))
    a.b[4:-1] = np.diag(72/(MU*LENGTH*b.w**2))
    a.z0 = np.eye(size)[-1]
    y,z = a.templates("R",8)
    # Remove the repeated common command from all non-constant columns.
    common_y = y[:,-1:].copy()
    common_z = (z[:,1:2]).copy()
    y[:,1:] -= common_y
    z[:,1:] -= common_z
    return y[:K,:,:4],z[:K]


def whiten(b,y,z):
    H = b.H[:4]
    noise = np.diag(SD[:4]**2)
    P = np.eye(2*M)
    state = np.zeros((y.shape[1],2*M))
    blocks,steps = [],[]
    for k in range(K):
        S = H @ P @ H.T+noise
        W = np.linalg.inv(np.linalg.cholesky(S)).T
        gain = np.linalg.solve(S,H @ P)
        diff = y[k]-state @ H.T
        blocks.append((diff @ W).T)
        state += diff @ gain
        J = np.eye(2*M)-gain.T @ H
        P = J @ P @ J.T+gain.T @ noise @ gain
        steps.append((W,gain))
        if k<SCORE:
            P = b.F @ P @ b.F.T+b.Q
            P = .5*(P+P.T)
            state = state @ b.F.T
    return np.vstack(blocks),z[-1]-state @ b.C,float(b.C @ P @ b.C),steps


class Model:
    def __init__(self):
        self.b = b = Beam()
        self.y,self.z = operators(b)
        A,o,self.var,self.steps = whiten(b,self.y,self.z)
        assert np.max(abs(A[:,-1]))<1e-13
        self.Q,self.R = np.linalg.qr(A[:,1:-1])
        self.o = o[1:]
        self.base = self.z[-1,0]
        self.bias = o[0]
        # E sum p_i^2 = 1/2 under Dirichlet(1,1,1).
        s,w = leggauss(80)
        f = points(b,np.r_[(s-1)/2,(s+1)/2])
        w = np.tile(w,2)/4
        self.mu = w @ f
        cov = ((f-self.mu).T*w) @ (f-self.mu)*.5
        self.cov = cov
        L = np.linalg.cholesky(cov)
        u,self.sing,_ = np.linalg.svd(self.R @ L[:-1],full_matrices=False)
        self.U = u
        self.T = u/np.hypot(1,self.sing)
        self.Wmean = self.R @ self.mu[:-1]
        self.off = self.mu @ self.o
        self.slope = self.T.T @ self.R @ cov[:-1] @ self.o
        self.kfrisk = float(self.var+self.o @ cov @ self.o-self.slope @ self.slope)
        self.reflect = np.where(np.array([1,-1,1]+[(-1)**(i+1) for i in range(M)])==1,-1,1)
        # s -> -s, mode one is even. Conjugate by the QR operator.
        r = self.R @ np.diag(self.reflect) @ np.linalg.inv(self.R)
        self.signs = np.sign(np.diag(u.T @ r @ u))
        self.audit = dict(orth=float(np.max(abs(self.Q.T @ self.Q-np.eye(D)))),
                     singular=self.sing,parity=self.signs,kf_risk=self.kfrisk,
                     kf_rmse=np.sqrt(self.kfrisk),conditional_variance=self.var,
                     operator_diagonal=np.diag(self.R),offset=self.o,
                     static_coupling=self.R[:3,3:],
                     static_error=np.linalg.inv(self.R[:3,:3]),
                     symmetry_error=float(np.max(abs(u.T @ r @ u-np.diag(self.signs)))))
        self.verify()

    def verify(self):
        from beam_filter import LOADS
        h = []
        for loads in LOADS:
            a,p = np.asarray(loads).T
            h.append(profile(self.b,(a-1)/.75,p/72))
        h = np.asarray(h)
        y,z = self.b.templates("R",8)
        yy,zz = self.signals(h)
        self.audit["template_y_max"] = float(abs(y[:K,:,:4]-yy).max())
        self.audit["template_z_max"] = float(abs(z[:K]-zz).max())
        assert max(self.audit["template_z_max"],self.audit["template_y_max"])<1e-9
        a = self.R[:3,:3]
        assert np.all(np.isfinite(a))
        assert np.max(abs(self.model_y_cov()-np.eye(D)))<1e-7
        assert self.audit["symmetry_error"]<1e-4,self.audit["symmetry_error"]

    def model_y_cov(self):
        a = self.T.T @ self.R
        return a @ self.cov[:-1,:-1] @ a.T+self.T.T @ self.T

    def signals(self,h):
        c = np.column_stack((np.ones(len(h)),h))
        y = (self.y.transpose(0,2,1).reshape(K*4,-1) @ c.T).reshape(K,4,-1).transpose(0,2,1)
        return y,self.z @ c.T

    def compress(self,y):
        b = self.b
        state = np.zeros((y.shape[1],2*M))
        wt = np.zeros((len(state),D))
        for k,(W,gain) in enumerate(self.steps):
            delta = y[k,:,:4]-self.y[k,0]-state @ b.H[:4].T
            wt += (delta @ W) @ self.Q[4*k:4*k+4]
            state += delta @ gain
            if k<SCORE:
                state = state @ b.F.T
        return wt,state @ b.C+self.base

    def pack(self,w,target):
        x = (w-self.Wmean) @ self.T
        linear = self.off+x @ self.slope
        return dict(w=w,x=x,target=target,linear=linear,residual=target-linear)

    def compact(self,n,seed):
        # Joint distribution after subtracting the common, observed KF term.
        rng = np.random.default_rng(seed)
        h,_,_ = draw(self.b,rng,n)
        w = h[:,:-1] @ self.R.T+rng.normal(size=(n,D))
        target = h @ self.o+np.sqrt(self.var)*rng.normal(size=n)
        return self.pack(w,target)

    def raw(self,n,seed):
        rng = np.random.default_rng(seed)
        h,s,p = draw(self.b,rng,n)
        y,z = self.signals(h)
        state = rng.normal(size=(n,2*M))
        for k in range(K):
            if k:
                state = state @ self.b.F.T+rng.normal(size=state.shape) @ self.b.chol.T
            y[k] += state @ self.b.H[:4].T+rng.normal(size=(n,4))*SD[:4]
            z[k] += state @ self.b.C
        w,common = self.compress(y)
        data = self.pack(w,z[-1]-common)
        data.update(s=s,p=p,common=common,truth=z[-1])
        return data,y

    def check_normal(self):
        # Independent sensor operator and static beam calculation for random loads.
        h,s,p = draw(self.b,np.random.default_rng(27200),8)
        a = copy.copy(self.b)
        eq = np.stack([equilibrium(list(zip(1+.75*v,72*q))) for v,q in zip(s,p)])
        a.base,a.z0 = eq[:,:5],eq[:,5]
        a.b = np.stack([sum(72*weight*a.phi(1+.75*point) for point,weight in zip(v,q))
                        /(MU*LENGTH*a.w**2) for v,q in zip(s,p)])
        y,z = a.templates("R",8)
        yy,zz = self.signals(h)
        d = max(abs(y[:K,:,:4]-yy).max(),abs(z[:K]-zz).max())
        assert d<1e-8
        self.audit["independent_load_max"] = d

