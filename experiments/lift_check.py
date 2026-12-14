"""Independent Bellman solver and bound for beam_stage1. Single-channel four-point geometry."""
import os
for thread in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[thread]='1'
from beam_stage1 import Beam, R, T, PENALTY, CAPS, SIGMAS, summary, write_json
import argparse
from pathlib import Path
import time, sys, subprocess, hashlib, platform, json
import numpy as np
import scipy
from scipy.special import ndtr
from scipy.ndimage import map_coordinates, spline_filter


def positive2(m,sd):
    t=m/sd
    return (m*m+sd**2)*ndtr(t)+m*sd*np.exp(-.5*t*t)/np.sqrt(2*np.pi)


def transition_matrix(grid,F,cov,order):
    """Expected cardinal cubic interpolant at a Gaussian transition for one pair of states."""
    n=len(grid)
    pts=np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1).reshape(-1,2)
    mu=(pts@F.T-grid[0])/(grid[1]-grid[0])
    # Represent the dense coefficients of the natural cubic interpolant in nodal values.
    from scipy.interpolate import CubicSpline
    basis=CubicSpline(np.arange(n),np.eye(n),bc_type='natural')
    h,w=np.polynomial.hermite.hermgauss(order)
    q=np.array(np.meshgrid(h,h)).reshape(2,-1).T
    inc=q@(np.linalg.cholesky(cov)*np.sqrt(2)/(grid[1]-grid[0])).T
    weights=np.outer(w,w).ravel()/np.pi
    W=np.empty((n*n,n*n))
    for lo in range(0,len(mu),100):
        r=np.clip(mu[lo:lo+100,None]+inc,0.,n-1.)
        P=basis(r[...,0])*weights[None,:,None]
        Q=basis(r[...,1])
        W[lo:lo+100]=(P.transpose(0,2,1)@Q).reshape(len(r),-1)
    assert np.max(abs(W.sum(1)-1))<1e-10
    return W.astype('f')


def slide(a,j):
    b=np.roll(a,(-j,-j),axis=(1,3))
    if j>0:
        b[:,-j:]=b[:,[-j-1]]
        b[:,:,:,-j:]=b[:,:,:,[-j-1]]
    else:
        b[:,:-j]=b[:,[-j]]
        b[:,:,:,:-j]=b[:,:,: ,[-j]]
    return b


def envelope(H,shift,r,cap):
    """One-dimensional minimization along both mode directions simultaneously.
    Split the infimal convolution if the largest admissible shift exceeds one cell.
    A constant action on each fraction has the same exact optimum by Jensen's inequality.
    """
    parts=max(1,int(np.ceil(shift*cap)))
    a=np.float32(shift/parts)
    limit=np.float32(a*cap)
    quad=np.float32(r/parts/(a*a))
    for _ in range(parts):
        r1,l1=slide(H,1),slide(H,-1)
        r2,l2=slide(H,2),slide(H,-2)
        # Quartic polynomial through the five points -2,-1,0,1,2.
        A=(8*(r1-l1)-(r2-l2))/12
        B=(16*(r1+l1)-(r2+l2)-30*H)/24+.5*quad
        C=(r2-l2-2*(r1-l1))/12
        D=(r2+l2-4*(r1+l1)+6*H)/24
        del r1,l1,r2,l2
        a0=np.clip(-A/np.maximum(2*B,quad),-limit,limit)
        for i in range(2):
            hess=2*B+a0*(6*C+a0*(12*D))
            grad=A+a0*(2*B+a0*(3*C+a0*(4*D)))
            a0=np.clip(a0-grad/np.maximum(hess,quad),-limit,limit)
        H=H+np.minimum(0.,a0*(A+a0*(B+a0*(C+a0*D))))
    return H


class Lift:
    def __init__(self,b,n,radius,order):
        self.b=b
        self.n=n
        self.radius=radius
        # x=S z, a common action shifts pre-transition coordinates z[1] and z[3] equally.
        pre=np.linalg.solve(b.F,b.D)
        scale=np.linalg.norm(pre[:2])
        S=np.zeros((4,4))
        for i in (0,2):
            u,v=pre[i:i+2]/scale
            S[i:i+2,i:i+2]=[[v,u],[-u,v]]
        self.S=S
        self.I=np.linalg.inv(S)
        self.j=self.I@pre
        assert np.allclose(self.j,[0,scale,0,scale])
        self.grid=np.linspace(-radius,radius,n)
        self.dx=self.grid[1]-self.grid[0]
        cov=self.I@b.W@self.I.T
        F=self.I@b.F@S
        self.M=[transition_matrix(self.grid,F[i:i+2,i:i+2],cov[i:i+2,i:i+2],order)
                for i in (0,2)]
        z=np.stack(np.meshgrid(*[self.grid]*4,indexing='ij'),axis=-1).reshape(-1,4)
        self.y=z@(b.F@S).T
        self.sd=np.sqrt(np.diag(b.C@b.W@b.C.T))
        self.means=self.y@b.C[:2].T
        self.q=.5*((self.y@b.Q*self.y).sum(1)+np.trace(b.Q@b.W))
        self.g=.5*((self.y@b.G*self.y).sum(1)+np.trace(b.G@b.W))
        self.coef={}
        self.values={}
        self.outside=0
        self.count=0

    def stage(self,k):
        b=self.b
        cost=self.q.copy()
        for i in range(4):
            mu=(1 if i<2 else -1)*self.means[:,i%2]-b.edges[k,i]
            cost+=PENALTY*positive2(mu,self.sd[i])
        cost*=b.weights[k]
        if k==b.N:
            cost+=self.g
        return cost.reshape((self.n,)*4).astype('f')

    def build(self):
        # W omits the state cost at the current time. Integrate that cost analytically.
        b,n=self.b,self.n
        W=None
        for k in reversed(range(b.N)):
            H=self.stage(k+1)
            if W is not None:
                L=self.M[0]@W.reshape(n*n,n*n)@self.M[1].T
                H+=L.reshape(H.shape)
            self.coef[k]=spline_filter(H,order=3,output='f',mode='mirror')
            W=envelope(H,self.j[1]/self.dx,b.h*R,b.cap)
            self.values[k]=W
            if not np.isfinite(W).all():
                raise FloatingPointError(k)
        self.origin=float(W[(n//2,)*4])
        del self.means,self.q,self.g,self.y,self.M

    def cont(self,k,z):
        return map_coordinates(self.coef[k],((z+self.radius)/self.dx).T,order=3,
                               prefilter=False,mode='mirror',output=float)

    def action(self,k,x):
        # Minimize again at the actual state. Limit the action, not the observed state.
        b=self.b
        z=x@self.I.T
        bad=(abs(z)+abs(self.j)*b.cap>self.radius).any(1)
        self.outside+=int(bad.sum())
        self.count+=len(z)
        us=np.linspace(-b.cap,b.cap,9)
        points=z[:,None]+us[None,:,None]*self.j
        v=self.cont(k,points.reshape(-1,4)).reshape(len(z),-1)+.5*b.h*R*us**2
        j=v.argmin(1).clip(1,len(us)-2)
        L,M,U=v[np.arange(len(z))[:,None],j[:,None]+np.arange(-1,2)].T
        delta=np.clip(.5*(L-U)/np.maximum(L+U-2*M,1e-12),-1,1)
        u=us[j]+delta*(us[1]-us[0])
        return u.clip(-b.cap,b.cap)

def cross_mean(phi,values):
    # Each fit is used only on a fresh half-sample. E[phi] is exactly zero.
    # Pool the two unbiased, correlated estimates.
    out=values.mean(1)
    halves=(slice(0,len(phi[0])//2),slice(len(phi[0])//2,None))
    for i,ids in enumerate(halves):
        z=phi[:,ids]
        z=z-z.mean(1,keepdims=True)
        y=values[:,ids]
        zt=z.transpose(0,2,1)
        coeff=np.linalg.solve(zt@z+1.5*np.eye(10),zt@y)
        out-=.5*(phi[:,halves[1-i]].mean(1)[:,None,:]@coeff)[:,0]
    return out


def martingale(d,data,noise,inner,seed,refine):
    """Unbiasedly center a causal approximation of the value gradient at each stage.
    Separate Gaussian ghost innovations at each state, including their negatives.
    Conditional unbiasedness uses only the ghost draws, not any PDE identity.
    """
    from beam_stage1 import expected_positive
    b=d.b
    npaths=len(data['cost'])
    rng=np.random.default_rng(seed)
    assert inner>=2 and inner%2==0
    chol=np.linalg.cholesky(b.W)
    end=data['states'][-1].copy()
    for f in noise[-b.sub:]:
        end=end@b.Fs.T+data['actions'][-1,:,None]*b.Ds+f
    # Gradient of accumulated dual penalty with respect to actions, frozen at the baseline path.
    adj=np.zeros_like(end)
    penalty=np.zeros((npaths,b.N))
    X=np.concatenate((data['states'],end[None]),0)
    for k in reversed(range(1,b.N+1)):
        x=X[k]
        mean=X[k-1]@b.F.T+data['actions'][k-1,:,None]*b.D
        z=x@b.C.T-b.edges[k]
        zin=mean@b.C.T-b.edges[k]
        dc=z.clip(min=0)-expected_positive(zin,d.sd)
        inc=b.weights[k]*((x-mean)@b.Q+2*PENALTY*dc@b.C)
        if k==b.N:
            inc+=(x-mean)@b.G
        else:
            # One common, deterministic interpolant in both terms.
            tab=d.values.pop(k)
            normals=rng.normal(size=(npaths,inner//2,4))
            ghost=normals@chol.T
            pts=np.concatenate([x[:,None],mean[:,None]+ghost,mean[:,None]-ghost],1)
            points=((pts.reshape(-1,4)@d.I.T+d.radius)/d.dx).T.copy()
            samples=[]
            for j in range(4):
                field=np.gradient(tab,d.dx,axis=j,edge_order=2)
                if refine:
                    from scipy.ndimage import correlate1d
                    field=correlate1d(tab,np.array([1,-8,0,8,-1])/(12*d.dx),axis=j,mode='nearest')
                vals=map_coordinates(field,points,order=2 if refine else 1,mode='mirror' if refine else 'nearest').reshape(npaths,1+inner)
                samples.append(vals)
            values=np.stack(samples,-1).astype(float)
            if refine:
                ix,iy=np.triu_indices(4)
                features=normals[:,:,ix]*normals[:,:,iy]-(ix==iy)
                mean_g=cross_mean(features,.5*(values[:,1:1+inner//2]+values[:,1+inner//2:]))
            else:
                mean_g=values[:,1:].mean(1)
            inc+=(values[:,0]-mean_g)@d.I
        adj=adj@b.F+inc
        penalty[:,k-1]=adj@b.D
    return X,penalty


def bound(d,data,noise,args):
    """Full-information convex minimization with an affine zero-mean penalty.
    Use a global supporting quadratic at any iterate, never a local objective as a lower bound.
    """
    from beam_stage1 import condensed
    b=d.b
    X,pen=martingale(d,data,noise,args.inner,args.seed+77130,args.refine)
    H,L,C,Z,sd,w,margin=condensed(b,0)
    wq=np.array([b.Q*b.weights[k+1] for k in range(b.N)])
    wq[-1]+=b.G
    q=np.einsum('kij,kpj->kpi',wq,X[1:])
    g=b.h*R*data['actions'].T.copy()
    adj=np.zeros_like(X[0])
    for k in reversed(range(b.N)):
        adj=adj@b.F+q[k]
        g[:,k]+=adj@b.D
    act=data['actions'].T.copy()
    z=(X[1:]@b.C.T).transpose(1,0,2).reshape(len(act),-1)-margin
    base=np.maximum(0,z)**2@(.5*w)
    assert np.max(abs(base-data['penalty']))<1e-9
    mu=b.h*R
    lip=np.linalg.eigvalsh(H+Z.T@(w[:,None]*Z))[-1]
    beta=(np.sqrt(lip)-np.sqrt(mu))/(np.sqrt(lip)+np.sqrt(mu))
    lo,hi=-b.cap-act,b.cap-act
    ZW=Z*w[:,None]
    # Work with displacements from the feasible DP path. Its penalty is identically zero.
    def dual(shift,iterations):
        f=g-shift
        u=np.zeros_like(f)
        y=u
        def grad(v):
            return v@H+f+(z+v@Z.T).clip(min=0)@ZW
        for _ in range(iterations):
            v=np.clip(y-grad(y)/lip,lo,hi)
            y=v+beta*(v-u)
            u=v
        raw=((.5*(u@H)+f)*u).sum(1)+((z+u@Z.T).clip(min=0)**2)@(.5*w)-base
        slope=grad(u)
        step=np.clip(u-slope/mu,lo,hi)-u
        correction=-(step*(slope+.5*mu*step)).sum(1)
        gap=correction-raw
        assert min(gap)>-1e-8 and min(correction)>-1e-9
        return gap,correction
    gap,cor=dual(pen,120)
    data['dual_gap']=gap
    data['dual_lower']=data['cost']-gap
    data['tangent_gap']=dual(pen,0)[0]
    data['clairvoyant_gap']=dual(0.,80)[0]
    print('dual (%)',round(100*gap.mean()/data['cost'].mean(),4), 'residual',
          round(cor.mean(),12),flush=True)
    return dict(dual_gap=float(gap.mean()),dual_lower=float(data['dual_lower'].mean()),
                dual_correct_mean=float(cor.mean()),dual_correct_max=float(cor.max()),
                gap_sd=float(gap.std(ddof=1)),ghost_seed=args.seed+77130,
                clairvoyant_gap=float(data['clairvoyant_gap'].mean()),
                tangent_gap=float(data['tangent_gap'].mean()))


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=964703)
    p.add_argument('--paths',type=int,default=4096)
    p.add_argument('--sigmas',type=float,nargs='+',default=SIGMAS)
    p.add_argument('--caps',type=float,nargs='+',default=CAPS)
    p.add_argument('--n',type=int,default=25)
    p.add_argument('--radius',type=float,default=4.4,help='domain radius in units of noise amplitude')
    p.add_argument('--order',type=int,default=7)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--sub',type=int,default=8)
    p.add_argument('--inner',type=int,default=0)
    p.add_argument('--refine',action='store_true')
    args=p.parse_args(argv)
    if args.refine:
        assert args.inner>=8 and args.inner%4==0
    assert args.n%2
    args.out.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    meta=dict(command=subprocess.list2cmdline(['python',*sys.argv]),python=sys.version,system=platform.platform(),
              numpy=np.__version__,scipy=scipy.__version__,seed=args.seed,paths=args.paths,
              source={k:hashlib.sha256((Path(__file__).parent/k).read_bytes()).hexdigest()
                     for k in ['beam_stage1.py','lift_check.py']},
              steps=args.steps,sub=args.sub,T=T,R=R,penalty=PENALTY,n=args.n,
              radius=args.radius,order=args.order,inner=args.inner,threads=1,results={})
    write_json(args.out/'run.json',meta)
    for sig in args.sigmas:
        for cap in args.caps:
            name=f'd4_s{sig:g}_c{cap:g}'
            b=Beam(4,sig,cap,args.steps,args.sub)
            noise=b.noise(args.paths,args.seed)
            start=time.perf_counter()
            d=Lift(b,args.n,sig*args.radius,args.order)
            d.build()
            t1=time.perf_counter()
            data=b.simulate(noise,d.action)
            t2=time.perf_counter()
            rec=dict(**summary(data),value0=d.origin,outside=d.outside/d.count,build_s=t1-start,
                     simulation_s=t2-t1,noise_hash=hashlib.sha256(noise.tobytes()).hexdigest())
            print(name, 'DP', round(rec['cost'],7),round(rec['value0'],7),round(rec['hit'],5),
                  round(rec['outside'],6),round(t1-start,2),round(t2-t1,2),flush=True)
            if args.inner:
                rec.update(bound(d,data,noise,args))
            rec['elapsed_s']=time.perf_counter()-start
            np.savez_compressed(args.out/(name+'.npz'),**data)
            meta['results'][name]=rec
            meta['total_s']=time.perf_counter()-t0
            write_json(args.out/'run.json',meta)
            del d
