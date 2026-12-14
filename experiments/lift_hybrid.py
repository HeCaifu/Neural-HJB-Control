"""Finite-horizon beam with frozen neural HJB tails. Run via compare.py --lift-hybrid."""
from beam_stage1 import R, PENALTY, write_json
from beam_stage2 import CASES, SEEDS, N, Backup, beam, unpack
from pathlib import Path
from scipy.special import ndtr
from time import perf_counter,perf_counter_ns
import argparse, hashlib, platform, subprocess, sys
import numpy as np
import scipy
from scipy.optimize import minimize
import torch


def bounds(b,mode):
    cap=np.full(N,b.cap)
    # A known temporary actuator derating in the middle 4 of 16 intervals.
    if mode=='limited':
        cap[6:10]*=.5
    return cap


def layers(root,case,seed,kind):
    with np.load(root/kind/f'{case}_{seed}.npz') as f:
        return unpack(f)


class Plan:
    """Cache a deterministic, open Gaussian, or feedback-covariance prediction problem.
    The last state contributes P plus the local penalty and optionally the trained residual.
    """
    def __init__(self,b,k,H,model,cap,net,analytic_tail=False):
        self.b=b
        n=min(b.N-k,H)
        self.n=n
        self.cap=cap[k:k+n]
        self.I=np.eye(n)
        self.mu=b.h*R
        self.K=b.K[k]
        A=np.eye(b.d)
        M=np.zeros((b.d,n))
        S=np.zeros((b.d,b.d))
        H0=self.mu*self.I
        L=np.zeros((b.d,n))
        zrows=[]
        def add(W,bias,alpha):
            sd=np.sqrt(np.maximum(0,((W@S)*W).sum(1)))
            zrows.append((W@A,W@M,bias,alpha,sd))
        for j in range(n):
            t=k+j+1
            A=b.F@A
            M=b.F@M
            M[:,j]=b.D
            if model!='det':
                F=b.F if model=='gauss' else b.F-np.outer(b.D,b.K[t-1])
                S=F@S@F.T+b.W
            Q=b.P[t] if j==n-1 else b.Q*b.weights[t]
            H0+=M.T@Q@M
            L+=A.T@Q@M
            add(b.C,-b.edges[t],np.full(4,PENALTY*b.weights[t]))
        self.dlin=np.zeros(n)
        if analytic_tail:
            # P[t] already accounts for the unbounded LQ continuation, up to
            # action-independent constants. Add only the missing future penalties.
            assert net is None and model in ('gauss','cov')
            for j in range(t,N):
                F=b.F-np.outer(b.D,b.K[j])
                A,M=F@A,F@M
                S=F@S@F.T+b.W
                add(b.C,-b.edges[j+1],np.full(4,PENALTY*b.weights[j+1]))
        if net is not None and t<N:
            w,bias,a,lin,_=net[t]
            add(w,bias*b.sig,a)
            self.dlin=b.sig*(lin@M)
        C,Z,e,a,sd=[np.concatenate(x,axis=0) for x in zip(*zrows)]
        self.L,self.H,self.C,self.Z,self.e=L,(H0+H0.T)*.5,C.T,Z.T,e
        self.A=a
        self.W=2*a[:,None]*Z
        self.W2=(self.W[:,:,None]*Z[:,None,:]).reshape(len(a),-1)
        self.stoch=model!='det'
        if self.stoch:
            self.sd=sd
            self.pdf=sd/np.sqrt(2*np.pi)
            self.recip=1/np.maximum(sd,1.e-20)
        self.worst=0.
        self.steps=0
        self.neg=0
        self.checked=0
        self.retries=0

    def moments(self,r):
        if not self.stoch:
            return np.maximum(r,0.),(r>0.).astype(float)
        t=r*self.recip
        p=ndtr(t)
        return r*p+self.pdf*np.exp(-.5*t*t),p

    def objective(self,u,f,m):
        y=m+u@self.Z
        pos,p=self.moments(y)
        sq=y*pos
        if self.stoch:
            sq+=p*(self.sd**2)
        return ((.5*(u@self.H)+f)*u).sum(1)+sq@self.A

    def eval(self,u,f,m):
        y=m+u@self.Z
        pos,p=self.moments(y)
        g=u@self.H+f+pos@self.W
        h=self.H+(p@self.W2).reshape(-1,self.n,self.n)
        return g,h

    def opt(self,x,initial=None,audit=False):
        m=x@self.C+self.e
        f=x@self.L+self.dlin
        if initial is None:
            initial=-np.linalg.solve(self.H,f.T).T
        cap=self.cap
        u=np.clip(initial,-cap,cap)
        ids=np.arange(len(x))
        result=np.empty_like(u)
        tol=2.e-8
        for it in range(36):
            g,h=self.eval(u,f,m)
            pg=u-np.clip(u-g,-cap,cap)
            err=np.max(abs(pg),axis=1)
            # A projected Newton step can stall when the active set changes.
            if it==35:
                for i in np.where(err>=tol)[0]:
                    self.retries+=1
                    def fun(z):
                        args=(z[None],f[i:i+1],m[i:i+1])
                        return self.objective(*args)[0],self.eval(*args)[0][0]
                    fit=minimize(fun,u[i],method='L-BFGS-B',jac=True,
                                 bounds=list(zip(-cap,cap)),options={'gtol':1e-10,'ftol':1e-15,'maxls':100})
                    u[i]=fit.x
                    err[i]=np.max(abs(fit.x-np.clip(fit.x-fit.jac,-cap,cap)))
                    if err[i]>=tol:
                        # A large clearance weight can make the rescaled Hessian
                        # poorly conditioned. Recheck after constrained SQP.
                        def scaled(z):
                            val,grad=fun(z)
                            return 100*val,100*grad
                        refit=minimize(scaled,u[i],method='SLSQP',jac=True,
                                       bounds=list(zip(-cap,cap)),options={'maxiter':500,'ftol':1e-14})
                        u[i]=refit.x
                        err[i]=np.max(abs(u[i]-np.clip(u[i]-fun(u[i])[1],-cap,cap)))
                    if err[i]>=tol:
                        raise RuntimeError(f'Projected gradient residual {err[i]} after retry')
            done=(err<tol)|(it==35)
            if audit:
                eig=np.linalg.eigvalsh(h)[:,0]
                self.checked+=len(eig)
                self.neg+=int(np.sum(eig<0))
                self.steps+=len(eig)
            if done.any():
                if audit:
                    self.worst=max(self.worst,float(err[done].max()))
                result[ids[done]]=u[done]
                if done.all():
                    break
                use=~done
                ids,u,f,m,g,h=ids[use],u[use],f[use],m[use],g[use],h[use]
            active=((u<=-cap+1e-11)&(g>=0))|((u>=cap-1.e-11)&(g<=0))
            free=~active
            lhs=h*free[:,None,:]*free[:,:,None]+self.I*active[:,None,:]
            step=np.linalg.solve(lhs,-(g*free)[:,:,None])[:,:,0]
            v=np.clip(u+step,-cap,cap)
            # Try the projected Newton step, then fall back to a projected descent line.
            if it>0 or self.n>1:
                base=self.objective(u,f,m)
                for _ in range(16):
                    diff=v-u
                    slope=(g*diff).sum(1)
                    fail=(slope>=0)|(self.objective(v,f,m)>base+1e-4*slope+1e-14)
                    if not fail.any():
                        break
                    switch=(slope>=0)&fail
                    v[fail]=u[fail]+.5*diff[fail]
                    v[switch]=np.clip(u[switch]-g[switch],-cap,cap)
            u=v
        return result


class Rolling:
    def __init__(self,b,cap,window,model,net=None,analytic_tail=False):
        self.plans=[Plan(b,k,window,model,cap,net,analytic_tail) for k in range(N)]
        self.last=None
        self.audit=True

    def __call__(self,k,x):
        plan=self.plans[k]
        v=None
        if k>0:
            v=np.zeros((len(x),plan.n))
            v[:,:self.last.shape[1]-1]=self.last[:,1:]
        self.last=plan.opt(x,v,self.audit)
        return self.last[:,0]


class Network:
    def __init__(self,b,net,cap,method):
        self.b=b
        self.net=net
        self.cap=cap
        self.method=method
        if method=='one':
            self.back=[Backup(b,k,net[k+1] if k+1<N else None) for k in range(N)]
            for k in range(N):
                self.back[k].cap=cap[k]/b.sig

    def __call__(self,k,x):
        b=self.b
        z=x/b.sig
        if self.method=='one':
            a=self.back[k].evaluate(z)*b.sig
        else:
            w,t,alpha,lin,c=self.net[k]
            a=(np.maximum(z@w.T+t,0.)**2@alpha+z@(lin-b.K[k])+c)*b.sig
        return np.clip(a,-self.cap[k],self.cap[k])


def choice(b,cap,tag,net):
    if tag.startswith('blind_'):
        # Always enforce today's true limit. Keep the original nominal limit
        # at all future steps to isolate the contribution of the forecast.
        ctrl=choice(b,cap,tag[6:],net)
        for p in ctrl.plans:
            p.cap=p.cap.copy()
            p.cap[1:]=b.cap
        return ctrl
    if tag in ('one','direct'):
        return Network(b,net,cap,tag)
    if tag=='lqr':
        return lambda k,x:np.clip(-x@b.K[k],-cap[k],cap[k])
    model,n,tail=tag.split('_')
    return Rolling(b,cap,int(n),model,net if tail=='nn' else None,tail=='analytic')


PLAIN=['lqr','det_16_lq','gauss_16_lq','cov_16_lq','det_4_lq','gauss_2_lq','gauss_4_lq','cov_4_lq']
NEURAL=['direct','one','det_4_nn','gauss_2_nn','gauss_4_nn','cov_4_nn']
BLIND=['blind_gauss_2_nn','blind_cov_4_nn']
ANALYTIC=['gauss_2_analytic','cov_4_analytic']

def one_case(args,case):
    b=beam(case)
    noise=b.noise(args.paths,args.seed)
    test=b.simulate(b.noise(32,76123),lambda k,x:np.clip(-x@b.K[k],-b.cap,b.cap))['states']
    folder=args.out/case
    folder.mkdir(exist_ok=False)
    logs=[]
    begin=perf_counter()
    meta=dict(command=subprocess.list2cmdline(['python',*sys.argv]),case=case,model=b.info(),python=sys.version,
              platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
              hash=hashlib.sha256(noise.tobytes()).hexdigest(),seed=args.seed,paths=args.paths,
              torch_threads=torch.get_num_threads(),timing_seed=76123,sources={},weights={})
    for name in ['lift_hybrid.py','beam_stage1.py','beam_stage2.py']:
        meta['sources'][name]=hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
    for seed in SEEDS:
        for kind in ('value','direct'):
            path=args.nets/kind/f'{case}_{seed}.npz'
            meta['weights'][path.name+kind]=hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(folder/'meta.json',meta)
    for mode in args.modes:
        cap=bounds(b,mode)
        for method in args.methods:
            for seed in SEEDS if method in NEURAL+BLIND else [0]:
                net=None if not seed else layers(args.nets,case,seed,'direct' if method=='direct' else 'value')
                start=perf_counter()
                ctrl=choice(b,cap,method,net)
                setup=perf_counter()-start
                start=perf_counter()
                data=b.simulate(noise,ctrl)
                duration=perf_counter()-start
                row=dict(mode=mode,case=case,method=method,seed=seed,setup_s=setup,simulation_s=duration,
                         kkt=0.,negative=0.,evals=0.)
                if isinstance(ctrl,Rolling):
                    row.update(kkt=max(v.worst for v in ctrl.plans),negative=sum(v.neg for v in ctrl.plans),
                               evals=sum(v.checked for v in ctrl.plans),retries=sum(v.retries for v in ctrl.plans))
                    ctrl.audit=False
                assert (abs(data['actions'])<=cap[:,None]+1e-9).all()
                data['sat']=(abs(data['actions'])>=cap[:,None]-1e-6).mean(0)
                row.update({key:float(v.mean()) for key,v in data.items() if v.ndim==1})
                samples=[]
                for i in range(-2,args.bench):
                    for k in range(N):
                        x=test[k,i:i+1] if i>=0 else test[k,0:1]
                        pre=perf_counter_ns()
                        ctrl(k,x)
                        if i>=0:
                            samples.append((perf_counter_ns()-pre)/1000)
                row.update(p50_us=float(np.median(samples)),p95_us=float(np.percentile(samples,95)))
                np.savez_compressed(folder/f'{mode}_{method}_{seed}.npz',**{k:v for k,v in data.items() if v.ndim==1},
                                    lat_us=samples,act=data['actions'][:,:64])
                logs.append(row)
                write_json(folder/'metrics.json',logs)
                print(case,mode,method,seed,'J %.8f hit %.3f KKT %.2g ms %.3f s %.1f'%(row['cost'],row['hit'],row['kkt'],.001*row['p50_us'],perf_counter()-begin),flush=True)
    meta['total_s']=perf_counter()-begin
    write_json(folder/'meta.json',meta)


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('--nets',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
    parser.add_argument('--modes',nargs='+',choices=['nominal','limited'],default=['nominal','limited'])
    parser.add_argument('--methods',nargs='+',choices=PLAIN+NEURAL+BLIND+ANALYTIC,default=PLAIN+NEURAL)
    parser.add_argument('--paths',type=int,default=4096)
    parser.add_argument('--seed',type=int,default=964703)
    parser.add_argument('--bench',type=int,default=12)
    args=parser.parse_args(argv)
    assert 0<args.bench<=32
    args.out.mkdir(parents=True,exist_ok=True)
    for case in args.cases:
        one_case(args,case)
