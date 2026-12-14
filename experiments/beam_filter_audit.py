"""Independent batch Gaussian calculation at t=0.50. No sequential filter."""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax, expit, roots_hermitenorm

from beam_filter import dump,table
from beam_filter_dynamic import Beam,M,SCORE,START,SD,GROUPS


def observation_covariance(b):
    n = SCORE+1
    power = np.eye(2*M)
    blocks=[]
    cross=[]
    for _ in range(n):
        blocks.append(b.H @ power @ b.H.T)
        cross.append(b.H @ power.T @ b.C)
        power = b.F @ power
    # row i column j: H F^(i-j) H' for i>=j, transpose otherwise
    blocks[0] += np.diag(SD**2)
    lag = np.arange(n)[:,None]-np.arange(n)
    both = np.concatenate([blocks,np.array(blocks[:0:-1]).transpose(0,2,1)],axis=0)
    return both[lag].transpose(0,2,1,3).reshape(5*n,5*n), np.concatenate(cross[::-1])


def binary_mixture(D):
    # E[p(1-p)] under equally likely normal classes; log odds given the first class.
    def integrand(x):
        y = D*(x+D/2)
        return np.exp(-x*x/2)*expit(y)*expit(-y)/np.sqrt(2*np.pi)
    return quad(integrand,-12,12,epsabs=1e-14,epsrel=1e-13,points=[0])[0]


def nested_integral(left,right,weights,covstat,quad_n):
    """Integrate the squared posterior-mean difference without sampling.

    With the load pair fixed, condition on the first of its two equally likely
    members (symmetry). Each estimate is a linear statistic plus one logistic.
    Condition the linear part on the two standardized score differences.
    """
    x,w=roots_hermitenorm(quad_n)
    w=w/np.sqrt(2*np.pi)
    j,k=5*GROUPS.index(left),5*GROUPS.index(right)
    I=np.eye(len(covstat))
    lin=I[j+4]-I[k+4]
    var=lin @ covstat @ lin
    result=0.
    for first in (0,2):
        cols=[]
        for offset,g in ((j,left),(k,right)):
            a=weights[g][0]
            u=I[offset+first+1]-I[offset+first]
            amp=a[first+1]-a[first]
            d=np.sqrt(max(0.,u @ covstat @ u))
            # When d>50 the wrong-class posterior has negligible second moment.
            if d>50:
                amp=0.
            if d<1e-6 or d>50:
                u=np.zeros_like(u)
                d=0.
            else:
                u=u/d
            cols.append((u,amp,d))
        (u,du,di),(v,dv,dj)=cols
        rho=np.clip(u @ covstat @ v,-1.,1.)
        U=x[:,None]
        V=rho*U+np.sqrt(1-rho*rho)*x[None,:]
        h=du*expit(di*U-di*di/2)-dv*expit(dj*V-dj*dj/2)
        cross=(lin @ covstat @ u)*du*(w @ (x*expit(di*x-di*di/2)))
        cross-=(lin @ covstat @ v)*dv*(w @ (x*expit(dj*x-dj*dj/2)))
        result+=.5*(var+2*cross+w @ (h*h) @ w)
    return result


def audit(out):
    b = Beam()
    cov,cross = observation_covariance(b)
    rows,checks,info,det,windows = [],[],{},[],[]
    n = 131072
    for kind in ("P","R"):
        sy,sz=b.templates(kind,16)
        full = sy[:SCORE+1].transpose(0,2,1).reshape(-1,4)
        full -= full.mean(axis=1,keepdims=True)
        z=sz[SCORE]
        Qs,params={},{}
        extra=[f"{s}_{start}" for s in (0,1) for start in range(25,200,25)] if kind=="R" else []
        for g in [*GROUPS,*extra]:
            m=4+int(g[0])
            start=int(g[2:]) if g in extra else (0 if g[1]=="F" else START)
            idx=np.arange(len(full)).reshape(-1,5)[start:,:m].ravel()
            mat=cov[np.ix_(idx,idx)]
            S=full[idx]
            C=cross[idx]
            q=cho_solve(cho_factor(mat),np.column_stack([S,C]))
            gram=S.T @ q[:,:4]
            vib=b.C @ b.C-C @ q[:,4]
            a=z-S.T @ q[:,4]
            D=np.sqrt(
                np.maximum(np.einsum("nij,nij->ij",S[:,:,None]-S[:,None,:],
                   q[:,:4,None]-q[:,None,:4]),0))
            # Reveal only membership of {A,B} or {C,D}. Within each group, integrate 1D.
            risk=vib+sum(.5*(a[i]-a[i+1])**2*binary_mixture(D[i,i+1]) for i in (0,2))
            min_d=D[:2,2:].min()
            # Bound the lost between-group variance by the sum of cross-pair overlaps.
            logbound=np.log10(.5*np.ptp(a)**2)-min_d**2/(8*np.log(10))
            assert logbound < -100
            affine=vib+(a-a.mean()) @ np.linalg.solve(4*np.eye(4)+gram,a-a.mean())
            if kind=="R":
                windows.append(dict(sensor=int(g[0]),from_ms=start,rmse=np.sqrt(risk),
                                    linear_rmse=np.sqrt(affine),Dab=D[0,1],Dcd=D[2,3]))
            if g in extra:
                continue
            Qs[g]=np.zeros((len(full),5))
            Qs[g][idx]=q
            rows.append(dict(kind=kind,view=g,bayes_mse=risk,bayes_rmse=np.sqrt(risk),vib=vib,
                             lmmse=affine,headroom=1-risk/affine,Dab=D[0,1],Dcd=D[2,3],
                             log10_cross_bound=logbound))
            params[g]=(a,.5*np.diag(gram),vib)
        # Sample all nested sufficient statistics jointly, preserving shared frames and sensors.
        Q=np.hstack(list(Qs.values()))
        covstat=Q.T @ cov @ Q
        risk_map={r["view"]:r["bayes_mse"] for r in rows if r["kind"]==kind}
        for l,r in (("0L","0F"),("0L","1L"),("1L","1F"),("0F","1F")):
            d=risk_map[l]-risk_map[r]
            m=nested_integral(l,r,params,covstat,96)
            fine=nested_integral(l,r,params,covstat,192)
            det.append(dict(kind=kind,left=l,right=r,variance_drop=d,mean_shift_sq=fine,
                            residual=d-fine,refinement=m-fine))
            assert abs(d-fine)<1e-8,(l,r,d,fine)
        vals,vecs=np.linalg.eigh((covstat+covstat.T)/2)
        assert vals.min()>-1e-8
        info[kind+"_min_eig"]=vals.min()
        rng=np.random.default_rng([27117,ord(kind)])
        stats=rng.normal(size=(n,len(vals))) @ (vecs*np.sqrt(np.maximum(0.,vals))).T
        stats+=(full.T @ Q)[np.arange(n)%4]
        results={}
        for g,part in zip(GROUPS,np.split(stats,4,axis=1)):
            a,bias,vib=params[g]
            w=softmax(part[:,:4]-bias,axis=1)
            m=w @ a
            results[g]=(m+part[:,4],vib+np.sum(w*(a-m[:,None])**2,axis=1))
        for left,right in (("0F","1L"),("0L","0F"),("0L","1L"),("1L","1F"),("0F","1F")):
            x,v=results[left]
            y,u=results[right]
            diff=v-u
            name="primary"
            if (left,right)!=("0F","1L"):
                diff=diff-(x-y)**2
                name="nested"
            se=np.sqrt(diff.reshape(-1,4).var(axis=0,ddof=1).mean()/n)
            checks.append(dict(kind=kind,check=name,left=left,right=right,n=n,mean=diff.mean(),
                               se=se,lo=diff.mean()-1.96*se,hi=diff.mean()+1.96*se))
    table(out/"integral.csv",rows)
    table(out/"validation.csv",checks)
    table(out/"nested_integral.csv",det)
    table(out/"start_time.csv",sorted(windows,key=lambda row:(row["sensor"],row["from_ms"])))
    dump(out/"audit.json",dict(seed=27117,n=n,**info))

