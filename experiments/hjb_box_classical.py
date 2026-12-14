"""Classical comparators for end actuation and saturated HJB, CPU / double precision."""
from hjb_box_ref import (CAP, T, LEVEL, CLOCK, actuators, system, gauss_data, GH, GW, logcosh)
import numpy as np
from scipy.interpolate import CubicHermiteSpline, RectBivariateSpline
from scipy.linalg import expm


def intervals(steps):
    start=0.
    for end in sorted(set(CLOCK+[.25,.5,.75])):
        count=int(np.ceil((end-start)*steps))
        h=(end-start)/count
        yield end, start, h, count
        start=end


def reduced(d,profile,steps=12,size=201,order=4):
    """C only. Matrix Riccati ODE and 1D semilinear equation with frozen Gaussian steps."""
    A,g,m=system(d)
    n=d//2
    ends=n+actuators(d,'C')
    state=np.zeros((d+1,d+1))
    state[:d,:d]=np.diag(g)
    state[:d,d]=state[d,:d]=g*m
    state[d,d]=.5*(m*g)@m
    J=np.zeros_like(state)
    J[:d,:d]=A
    z=np.linspace(-16.,16.,size)
    w=-logcosh(z)
    wz=-np.tanh(z)
    nodes,weights=np.polynomial.hermite.hermgauss(order)
    weights/=np.sqrt(np.pi)
    data={}
    def intensity(t):
        return LEVEL**2*np.interp(t,[0,.25,.5,.75,1],profile)
    def rhs(t,y):
        rho=intensity(t)
        a=y@J
        v=y[:,ends]
        v2=a+a.T-rho*(v@v.T)
        v2[d,d]=.5*rho*np.trace(y[n:d,n:d])
        return T*v2
    for end,start,h,count in intervals(steps):
        for j in range(count):
            t=start+j*h
            k1=rhs(t,state)
            k2=rhs(t+h/2,state+h/2*k1)
            mid=state+h/2*k2
            k3=rhs(t+h/2,mid)
            k4=rhs(t+h,state+h*k3)
            state+=h/6*(k1+2*(k2+k3)+k4)
            r=mid[:d,d]
            alpha=intensity(t+h/2)*(r[n:]@r[n:])
            beta=intensity(t+h/2)*(r[ends]@r[ends])
            if alpha<1e-20:
                continue
            lam=beta/alpha
            arg=z[:,None]+np.sqrt(2*T*h*alpha)*nodes
            spline=CubicHermiteSpline(z,w,wz)
            wc=spline(arg)
            dc=spline(arg,1)
            # Both tails are linear up to exponentially small corrections.
            edge=np.abs(z)>14.
            wc[edge]=w[edge,None]-np.sign(z[edge,None])*(arg[edge]-z[edge,None])
            dc[edge]=-np.sign(z[edge,None])
            diff=np.expm1(-lam*(wc-w[:,None]))
            dm=diff@weights
            w=w-np.log1p(dm)/lam if lam>1.e-10 else wc@weights
            wz=(((1+diff)*dc)@weights)/(1+dm)
        if end in CLOCK:
            data[end]=(state.copy(),CubicHermiteSpline(z,w,wz))
    def query(x,t):
        u,s=data[t]
        r=u[:d,d]
        xp=x@u[:d,:d]
        y=x@r
        if np.max(np.abs(y))>14:
            raise ValueError('extend the scalar grid')
        return .5*(x*xp).sum(-1)+u[d,d]+s(y),xp+s(y,1)[:,None]*r
    return query


def grid2(profile,steps,size):
    """B and BC, d=2. y=exp(A*T*tau)x removes drift. 2D central differences + RK4."""
    A,g,m=system(2)
    q=np.linspace(-4,4,size)
    dx=q[1]-q[0]
    x=np.stack(np.meshgrid(q,q,indexing='ij'),axis=-1)
    u=.5*((x*x)@g+(g*m)@m)-logcosh(x@(g*m))
    # Extend one cell using the local quadratic on each edge.
    ext=np.empty((size+2,size+2))
    data={}
    def rhs(t,y):
        rho=np.interp(t,[0,.25,.5,.75,1],profile)
        a,b=expm(A*T*t)[:,1]*(LEVEL*np.sqrt(rho)/dx)
        ext[1:-1,1:-1]=y
        ext[0,1:-1]=3*(y[0]-y[1])+y[2]
        ext[-1,1:-1]=3*(y[-1]-y[-2])+y[-3]
        ext[:,0]=3*(ext[:,1]-ext[:,2])+ext[:,3]
        ext[:,-1]=3*(ext[:,-2]-ext[:,-3])+ext[:,-4]
        l,r=ext[:-2,1:-1],ext[2:,1:-1]
        v,w=ext[1:-1,:-2],ext[1:-1,2:]
        z=.5*(a*(r-l)+b*(w-v))
        action=np.clip(-z,-CAP,CAP)
        mixed=ext[2:,2:]-ext[2:,:-2]-ext[:-2,2:]+ext[:-2,:-2]
        diffusion=a*a*(l+r-2*y)+b*b*(v+w-2*y)+.5*a*b*mixed
        return T*(.5*diffusion+action*(z+.5*action))
    for end,start,h,count in intervals(steps):
        for j in range(count):
            t=start+j*h
            k1=rhs(t,u)
            k2=rhs(t+.5*h,u+.5*h*k1)
            k3=rhs(t+.5*h,u+.5*h*k2)
            k4=rhs(t+h,u+h*k3)
            u+=h/6*(k1+2*(k2+k3)+k4)
        if end in CLOCK:
            data[end]=(expm(A*T*end),RectBivariateSpline(q,q,u))
    def query(x,t):
        F,s=data[t]
        y=x@F.T
        assert np.max(abs(y))<3.9
        a,b=y.T
        return s.ev(a,b),np.column_stack([s.ev(a,b,dx=1),s.ev(a,b,dy=1)])@F
    return query


def passive(d,case,profile,steps=48):
    """No control. Exact Gaussian moments up to time integration and 1D quadrature."""
    table={}
    for t in CLOCK:
        F,g,m,b,h,parts,H,stack=gauss_data(d,case,t,steps,profile)
        S=h*sum(D@D.T for D in parts)
        P=F.T@(g[:,None]*F)
        r=F.T@b
        c=.5*((m*g)@m+g@S.diagonal())
        table[t]=(P,r,c,np.sqrt(b@S@b)*GH)
    def query(x,t):
        P,r,c,noise=table[t]
        xp=x@P
        z=(x@r)[:,None]+noise
        return .5*(x*xp).sum(1)+c-logcosh(z)@GW,xp-(np.tanh(z)@GW)[:,None]*r
    return query
