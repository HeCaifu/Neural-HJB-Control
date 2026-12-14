"""A posteriori certificates for the original convex beam costs on archived paths.
No training and no change to a controller. See results/beam_questions/README.md.
"""
from beam_modes import ModalBeam, unpack, R, N
from beam_stage1 import PENALTY
from lift_hybrid import Network, bounds
from pathlib import Path
import numpy as np
import scipy
from scipy.special import ndtr, ndtri
import torch
import json, sys, hashlib, argparse, csv, platform

CPU=Path("results/windows_ryzen7h260_cpu")
OLD=CPU/'20261213_beam_modes_w80_i400_v2'
TRIAL=CPU/'20261213_lift_hybrid_n16_v1/trial'
CERT=CPU/'20261213_lift_cert_s16_p4096_v1'
SEEDS=(113,227,331)
DIMS=(4,8,16,32,64)
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def read(f):
    return json.loads(f.read_text(encoding="utf8"))

def save(f,rows):
    with f.open('w',encoding='utf8',newline='') as dst:
        w=csv.DictWriter(dst,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def compare(name,cost,feasible,lower,nref):
    # Two one-sided bounds for each comparator. Bonferroni within this table.
    j=cost.mean()
    def saving(other):
        r=other.mean()/j
        return 100*(1-r),100*(other-r*cost).std(ddof=1)/np.sqrt(len(cost))/j
    a,se=saving(feasible)
    b,sd=saving(lower)
    z=ndtri(1-.05/(2*nref))
    return dict(method=name,n=len(cost),cost=j,feasible=feasible.mean(),dual=lower.mean(),
                achieved_pct=a,upper_est_pct=b,se_achieved=se,se_upper=sd,
                lo_pct=max(0,a-z*se),hi_pct=b+z*sd,nref=nref)

def matrices(b):
    F=np.eye(b.d)
    D=np.zeros(b.d)
    W=np.zeros_like(F)
    for j in range(b.sub):
        F=b.Fs@F
        D=b.Fs@D+b.Ds
        W=b.Fs@W@b.Fs.T+b.Ls@b.Ls.T
    for a,t in [(F,b.F),(D,b.D),(W,b.W)]:
        np.testing.assert_allclose(a,t,atol=2.e-13,rtol=1.e-11)
    return F,D,W

def cert64(b,noise,net,archive):
    F,D,W=matrices(b)
    ctrl=Network(b,net,bounds(b,'nominal'),'one')
    nu=b.h*R
    n=noise.shape[1]
    H=nu*np.eye(N)
    x=np.zeros((n,b.d))
    A=np.zeros((b.d,N))
    g=np.zeros((n,N))
    beta=np.zeros_like(g)
    M=[]
    base=[]
    penalty=[]
    states=[x]
    errors=[]
    old=archive['actions'].T
    f0=.5*nu*(old**2).sum(axis=1)
    for j in range(1,N+1):
        u=old[:,j-1]
        errors.append(abs(ctrl(j-1,x)-u).max())
        mean=x@F.T+u[:,None]*D
        for w in noise[(j-1)*b.sub:j*b.sub]:
            x=x@b.Fs.T+u[:,None]*b.Ds+w
        states.append(x)
        A=F@A
        A[:,j-1]=D
        Q=b.weights[j]*b.Q+(b.G if j==N else 0.)
        H+=A.T@Q@A
        g+=x@(Q@A)
        f0+=.5*(x*(x@Q)).sum(axis=1)
        # Realized minus conditional gradient of a fixed cost-to-go approximation.
        # Constant and linear residuals cancel. The remaining random terms are
        # linear in x or positive parts of Gaussian projections.
        B,off,c=b.C,-b.edges[j],np.full(4,PENALTY*b.weights[j])
        M.append(B@A)
        base.append(x@B.T+off)
        penalty.append(c)
        if j<N:
            w,t,a,lin,_=net[j]
            B=np.vstack((B,w))
            off=np.r_[off,b.sig*t]
            c=np.r_[c,a]
        s=np.sqrt(np.maximum(0,((B@W)*B).sum(axis=1)))
        m=mean@B.T+off
        z=np.divide(m,s,out=np.zeros_like(m),where=s>0)
        pos=np.where(s>0,m*ndtr(z)+s*np.exp(-.5*z*z)/np.sqrt(2*np.pi),np.maximum(m,0))
        e=(x-mean)@b.P[j].T+((np.maximum(x@B.T+off,0)-pos)*(2*c))@B
        beta+=e@A
    assert max(errors)<1.e-7,max(errors)
    assert np.max(abs(old))<=b.cap+1.e-12
    M=np.vstack(M)
    base=np.hstack(base)
    penalty=np.hstack(penalty)
    g+=nu*old
    def fg(d):
        p=np.maximum(base+d@M.T,0)
        val=f0+((g-beta+.5*d@H)*d).sum(1)+(p*p)@penalty
        return val,g-beta+d@H+(p*(2*penalty))@M
    lo,hi=-b.cap-old,b.cap-old
    d=np.zeros_like(old)
    first,_=fg(d)
    error=abs(first-archive['cost']).max()
    assert error<1.e-11
    # Every trial point yields a valid pathwise lower bound, including d=0.
    L=np.linalg.eigvalsh(H+(M.T*(2*penalty))@M)[-1]
    momentum=(np.sqrt(L)-np.sqrt(nu))/(np.sqrt(L)+np.sqrt(nu))
    best=np.full(n,-np.inf)
    up=np.full(n,np.inf)
    y=d.copy()
    for it in range(81):
        f,grad=fg(y)
        z=np.clip(y-grad/nu,lo,hi)
        q=z-y
        best=np.maximum(best,f+((grad+.5*nu*q)*q).sum(1))
        if it==0: start=best.copy()
        new=np.clip(y-grad/L,lo,hi)
        if it%10==0:
            up=np.minimum(up,fg(new)[0])
        y,d=new+momentum*(new-d),new
    assert np.all(best<=np.minimum(first,up)+1.e-11)
    # Independent direct state-space evaluation at a nonzero perturbation.
    uu=old+d
    xx=np.zeros_like(states[0])
    direct=.5*nu*(uu*uu).sum(1)
    for j in range(1,N+1):
        for w in noise[(j-1)*b.sub:j*b.sub]:
            xx=xx@b.Fs.T+uu[:,j-1,None]*b.Ds+w
        direct+=b.weights[j]*(.5*((xx@b.Q)*xx).sum(1)+PENALTY*(np.maximum(xx@b.C.T-b.edges[j],0)**2).sum(1))
    direct+=.5*((xx@b.G)*xx).sum(1)
    v,grad=fg(d)
    check=abs(direct-(beta*d).sum(1)-v).max()
    assert check<1.e-10
    eps=1.e-6
    step=np.sin(np.arange(N))
    diff=((fg(d+eps*step)[0]-fg(d-eps*step)[0])/(2*eps)-grad@step)
    assert abs(diff).max()<1.e-6
    stat=dict(max_act_error=float(max(errors)),max_cost_error=error,alt_cost_error=check,
              max_grad_error=abs(diff).max(),initial_gap_mean=float(np.mean(first-start)),
              lower=float(best.mean()),relaxed_gap_mean=float(np.mean(up-best)),
              max_beta_marginal_z=float(np.max(abs(beta.mean(0))/(beta.std(0,ddof=1)/np.sqrt(n)))))
    return best,stat

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=False)
    meta=dict(command=sys.argv,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
              torch=str(torch.__version__),system=platform.platform(),train_seeds=SEEDS,files={},audit={})
    def track(f):
        meta['files'][str(f)]=sha(f)
        return f
    for fn in ('compare.py','beam_ceiling.py','beam_modes.py','beam_stage1.py','beam_stage2.py','lift_hybrid.py'):
        track(Path(__file__).parent/fn)
    raw=OLD/'primary'
    log=read(track(raw/'run.json'))
    b=ModalBeam(64)
    noise=b.noise(log['n'],log['seed'])
    assert hashlib.sha256(noise.tobytes()).hexdigest()==log['hash']
    meta.update(seed=log['seed'],n=log['n'],noise_hash=log['hash'])
    values={}
    def load(tag):
        with np.load(track(raw/(tag+'.npz'))) as z:
            return {k:z[k] for k in ['cost','hit','effort','actions','peak']}
    dual=[]
    for seed in SEEDS:
        tag=f'd64_s{seed}'
        path=track(OLD/f'seed{seed}'/(tag+'.npz'))
        assert sha(path)==log['records'][tag]['hash']
        with np.load(path) as src: net=unpack(src)
        bound,stat=cert64(b,noise,net,load(tag))
        meta['audit'][seed]=stat
        print(seed,stat,flush=True)
        dual.append(bound)
    lower=np.mean(dual,axis=0)
    dim=[]
    for d in DIMS:
        for m,parts in [('neural',[load(f'd{d}_s{s}') for s in SEEDS]),('cov',[load(f'cov_16_lq_{d}')])]:
            r={k:np.mean([t[k] for t in parts],axis=0) for k in ['cost','hit','effort','peak']}
            values[f'{m}{d}']=r['cost']
            dim.append(dict(dim=d,method=m,**{k:x.mean() for k,x in r.items()},
                    cond=r['peak'].mean()/r['hit'].mean(),
                    omitted=log['records']['cov_16_lq_64']['omitted_signal_ratio'][str(d)]))
    for k in ['lqr','gauss_16_lq']:values[k]=load(k+'_64')['cost']
    save(a.out/'dimensions.csv',dim)
    rows=[compare(k,t,values['neural64'],lower,len(values)) for k,t in values.items()]
    save(a.out/'bound64.csv',rows)
    np.savez_compressed(a.out/'dual64.npz',lower_by_seed=np.stack(dual))
    # Re-evaluate 4D bounds for all seven methods in one family on common inputs.
    four=[]
    limits=read(track(CPU/'20261213_lift_limits_n16_p4096_v1/report.json'))
    for r,(sig,cap) in zip(limits['rows'],[(.18,1.1),(.36,1.1),(.6,.35)]):
        tag=f'd4_s{sig:g}_c{cap:g}'
        d=TRIAL/r['case']
        assert read(track(d/'meta.json'))['hash']==r['hash']==read(track(CERT/'tight33/run.json'))['results'][tag]['noise_hash']
        def cost(f):
            with np.load(track(f)) as z:return z['cost']
        with np.load(track(CERT/'tight33'/(tag+'.npz'))) as z:
            lb=z['dual_lower']
            record=dict(grid=z['cost'])
        for name in ['lqr','det','gauss']:record[name]=cost(CERT/'mpc'/tag/(name+'.npz'))
        record['cov']=cost(CERT/'cov'/(tag+'.npz'))
        for name in ['one','direct']:
            record[name]=np.mean([cost(d/f'nominal_{name}_{s}.npz') for s in SEEDS],axis=0)
        assert abs(lb.mean()-r['mean_dual'])<1.e-12 and abs(record['one'].mean()-r['mean_net'])<1.e-12
        for name,t in record.items():
            four.append(dict(case=r['case'],**compare(name,t,record['grid'],lb,21)))
    save(a.out/'bound4.csv',four)
    (a.out/'meta.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    print('done',flush=True)

