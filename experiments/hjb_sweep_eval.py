"""Independent reference checks, three conventional methods and query timing."""
from hjb_sweep import (system, exact, testing, mixture, evaluate_coefficients, info, metrics, Trial,
                       CLOCK, T, LEVEL, TEST, PROFILES, SEEDS)
from pathlib import Path
import json
import sys
import subprocess
import time
import hashlib
import numpy as np
import torch
from scipy.linalg import expm
from scipy.special import ndtri
from scipy.stats import qmc
from scipy.ndimage import map_coordinates
from scipy.fft import rfftn, irfftn, fftfreq, rfftfreq


def rk(d,f,steps):
    # Direct numerical integration of P,r,c after closure under the HJB.
    A,g,mu=system(d)
    n=d//2
    data=np.empty((steps+1,d+1,d+1))
    state=data[0]
    state[:d,:d]=np.diag(g)
    state[:d,d]=state[d,:d]=g*mu
    state[d,d]=.5*(mu**2*g).sum()
    op=np.zeros_like(state)
    op[:d,:d]=A
    def rhs(t,u):
        rho=np.interp(t,[0,.25,.5,.75,1],f)*LEVEL**2
        z=u @ op
        du=z+z.T-rho*(u[:,n:d] @ u[n:d])
        du[d,d]=.5*rho*(np.trace(u[n:d,n:d])-np.sum(u[d,n:d]**2))
        return T*du
    h=1/steps
    for i in range(steps):
        t=i*h
        k1=rhs(t,state)
        k2=rhs(t+h/2,state+h/2*k1)
        k3=rhs(t+h/2,state+h/2*k2)
        k4=rhs(t+h,state+h*k3)
        data[i+1]=state+h/6*(k1+2*k2+2*k3+k4)
        state=data[i+1]
    def query(x,t):
        j=min(int(steps*t),steps-1)
        u=data[j]+(steps*t-j)*(data[j+1]-data[j])
        return mixture(x,u[:d,:d],u[:d,d],u[d,d])
    return query,data.nbytes


def gaussian_setup(d, profile, order=6):
    # Store only propagator, covariance at the five knots and quadrature constants.
    A,g,mu=system(d)
    nodes,weights=np.polynomial.legendre.leggauss(order)
    n=d//2
    def advance(C,a,b):
        tmp=C.copy()
        for z,w in zip(nodes,weights):
            s=a+(z+1)*(b-a)/2
            M=expm(A*T*s)[:,n:]
            r=np.interp(s,[0,.25,.5,.75,1],profile)
            tmp += T*LEVEL**2*r*w*(b-a)/2*(M @ M.T)
        return tmp
    cov=[np.zeros((d,d))]
    for k in range(4):
        cov.append(advance(cov[-1],k*.25,(k+1)*.25))
    def at(t):
        j=min(int(4*t),3)
        return expm(A*T*t),advance(cov[j],j/4,t)
    return g,mu,at,(A.nbytes+g.nbytes+mu.nbytes+nodes.nbytes+weights.nbytes
                   +sum(c.nbytes for c in cov))


def rqmc(d,profile,power,seed):
    # Scrambled Sobol Gaussian quadrature, plus pathwise derivative through the terminal cost.
    g,mu,at,storage=gaussian_setup(d,profile)
    pts=qmc.Sobol(d,scramble=True,seed=seed).random_base2(power-1)
    z=ndtri(pts)
    z=np.concatenate((z,-z))
    b=g*mu
    c=.5*mu@b
    def query(x,t):
        F,C=at(t)
        lam,E=np.linalg.eigh(C)
        shifts=(z*np.sqrt(lam[::-1].clip(min=0)))@E[:,::-1].T
        center=x @ F.T
        mass=.5*(center**2*g).sum(1)+c
        l=(center@b)[:,None]+shifts@b
        coeff=shifts*g
        logw=np.logaddexp(l,-l)-np.log(2.)-center@coeff.T-.5*(shifts*coeff).sum(1)
        mx=logw.max(1)
        w=np.exp(logw-mx[:,None])
        den=w.sum(1)
        w/=den[:,None]
        grad=center*g+w@coeff-(w*np.tanh(l)).sum(1)[:,None]*b
        return mass-mx-np.log(den/len(z)),grad@F
    return query,storage+z.nbytes+b.nbytes


def fft_grid(d,f,m):
    # After exp(-V) and y=F x, the backward equation is a translation-invariant
    # heat equation. Fourier-collocate its evolution on a box for only d=2,4.
    g,mu,at,storage=gaussian_setup(d,f)
    radius=6.
    dx=2*radius/m
    x=np.arange(m)*dx-radius
    def square_vector(v,i):
        return v.reshape((1,)*i+(-1,)+(1,)*(d-1-i))
    # Separable construction of terminal data only, evolution uses full covariance.
    spec=0.
    for sign in [-1,1]:
        factors=[np.exp(-.5*g[i]*(x-sign*mu[i])**2) for i in range(d)]
        value=1.
        for i,v in enumerate(factors):
            value=value*square_vector(v,i)
        spec=spec+.5*rfftn(value)
    wave=[square_vector(2*np.pi*(rfftfreq if i==d-1 else fftfreq)(m,dx),i)
          for i in range(d)]
    # The same setup is used across query times. Cache transformed grids only
    # while solving a fixed set of time slices.
    def prepare(t):
        F,C=at(t)
        damp=np.zeros(spec.shape)
        for i in range(d):
            for j in range(i+1):
                damp += (.5 if i==j else 1.)*C[i,j]*wave[i]*wave[j]
        zf=spec*np.exp(-damp)
        sol=irfftn(zf, s=(m,)*d)
        # Periodic fourth-order differences of the physical-space transformed value.
        tables=[sol]
        for i in range(d):
            tables.append((np.roll(sol,2,i)-8*np.roll(sol,1,i)+8*np.roll(sol,-1,i)
                           -np.roll(sol,-2,i))/(12*dx))
        return F,tables
    slices=[prepare(t) for t in CLOCK]
    def query(x,t):
        F,tables=slices[CLOCK.index(t)]
        coord=((x@F.T+radius)/dx).T
        assert coord.min()>=0 and coord.max()<m
        a=np.stack([map_coordinates(v,coord,order=1,mode='grid-wrap',prefilter=False)
                    for v in tables],1)
        assert np.all(a[:,0]>0)
        return -np.log(a[:,0]),-(a[:,1:]/a[:,0:1])@F
    return query,sum(F.nbytes+sum(a.nbytes for a in tb) for F,tb in slices)


def neural(folder,d,method,seed,f):
    net=Trial(d,method=='deeponet')
    net.load_state_dict(torch.load(folder/method/f'{method}_{d}_{seed}.pt',map_location='cpu',
                                   weights_only=True))
    net.eval().requires_grad_(False)
    signal=torch.tensor(f,dtype=torch.float32)[None,:]
    def query(x,t):
        xx=torch.as_tensor(x,dtype=torch.float32)
        val,grad=net(xx,xx.new_full((1,1),t),signal)
        return val.numpy(),grad.numpy()
    return query


def median_time(fn,n):
    fn()
    times=[]
    for _ in range(n):
        t=time.perf_counter()
        fn()
        times.append(time.perf_counter()-t)
    return float(np.median(times))


def assess(query,x,truth,timing):
    pred=[query(xx,t) for xx,t in zip(x,CLOCK)]
    pred=tuple(np.stack(z) for z in zip(*pred))
    assert all(np.isfinite(z).all() for z in pred)
    row=metrics(pred,truth)
    if timing:
        row.update(query1_us=1.e6*median_time(lambda:query(x[3,:1],CLOCK[3]),41),
                   query256_us=1.e6*median_time(lambda:query(x[3],CLOCK[3]),15))
    return row


def validate_derivatives(d):
    errs=[]
    for op in (False,True):
        torch.manual_seed(664)
        m=Trial(d,op).double()
        # Recreate constant buffers at double precision.
        A,g,mu=system(d)
        m.A=torch.tensor(A); m.g=torch.tensor(g); m.m=torch.tensor(g*mu)
        m.c=torch.tensor(.5*(mu**2*g).sum())
        x=torch.rand(6,d,dtype=torch.double,requires_grad=True)
        t=torch.rand(6,1,dtype=torch.double,requires_grad=True)
        f=torch.rand(6,5,dtype=torch.double)+.5
        pred,g0=m(x,t,f)
        gx,gt=torch.autograd.grad(pred.sum(),(x,t),create_graph=True)
        tr=sum(torch.autograd.grad(gx[:,i].sum(),x,retain_graph=True)[0][:,i]
               for i in range(d//2,d))
        rho=x.new_tensor([np.interp(u,np.arange(5)/4,signal)
                          for u,signal in zip(t.detach().flatten().tolist(),f.tolist())])
        test=gt.flatten()-T*(((x@m.A.T)*gx).sum(1)+.5*rho*LEVEL**2*(tr-gx[:,d//2:].square().sum(1)))
        errs.append(max((test-m.residual(x,t,f)).detach().abs().max().item(),
                        (gx-g0).detach().abs().max().item()))
    assert max(errs)<1e-10
    return max(errs)


def run(out,models,dims):
    out.mkdir(parents=True,exist_ok=False)
    stats=info(subprocess.list2cmdline(['python',*sys.argv]))
    stats.update(eval_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 dimensions=dims, checks={}, rows=[])
    fits={}
    for m in ('pinn','deeponet'):
        doc=json.loads((models/m/'fit.json').read_text())
        assert doc['source_hash']==stats['source_hash']
        fits.update(doc['runs'])
    start=time.perf_counter()
    for d in dims:
        x=testing(d)
        check=stats['checks'][d]=dict(network_deriv=validate_derivatives(d))
        for label,f in PROFILES.items():
            flat=label=='flat'
            ref=evaluate_coefficients(x,exact(d,f))
            check[label]=assess(rk(d,f,1000)[0],x,ref,False)
            assert max(check[label]['vrel'],check[label]['grel']) < 2.e-9
            def record(m,seed,q,setup,store):
                row=assess(q,x,ref,flat)
                row.update(method=m,d=d,profile=label,seed=seed,
                           setup_s=setup, storage_bytes=int(store))
                stats['rows'].append(row)
                return row

            # Warm each fast setup outside timed passes. FFT stores eight query slices.
            for steps in ([4,16,64] if flat else [16]):
                s=median_time(lambda:rk(d,f,steps),5)
                q,nb=rk(d,f,steps)
                record('RK'+str(steps),0,q,s,nb)
                del q
            if flat:
                for k in (6,10):
                    for seed in SEEDS:
                        s=median_time(lambda:rqmc(d,f,k,seed),3)
                        q,nb=rqmc(d,f,k,seed)
                        record('Sobol'+str(2**k),seed,q,s,nb)
                        del q
                if d<=4:
                    for m in ([16,32,64,128] if d==2 else [16,32]):
                        t=time.perf_counter()
                        q,nb=fft_grid(d,f,m)
                        record('FFT'+str(m),0,q,time.perf_counter()-t,nb)
                        del q
            for method in (['pinn','deeponet'] if flat else ['deeponet']):
                for seed in SEEDS:
                    q=neural(models,d,method,seed,f)
                    fit=fits[f'{method}_{d}_{seed}']
                    row=record(method,seed,q,fit['seconds'],fit['saved_bytes'])
                    if flat:
                        assert abs(row['grel']-fit['grel']) < 1e-5
                    del q
        stats['elapsed_s']=time.perf_counter()-start
        (out/'sweep.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
        print('completed',d,'elapsed',round(stats['elapsed_s'],2),flush=True)
    import csv
    with (out/'rows.csv').open('w',newline='',encoding='utf-8-sig') as file:
        cw=csv.DictWriter(file,fieldnames=list(stats['rows'][0]))
        cw.writeheader()
        cw.writerows(stats['rows'])
