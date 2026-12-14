"""Matched finite mixture. Whiten observations and deterministic templates by one Kalman recursion."""
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import block_diag, expm, helmert
from scipy.optimize import brentq
from scipy.special import ndtr, softmax

from beam_filter import LOADS, LENGTH, EI, MU, check_static, dump, table

DT, M, LAST, SCORE, START = .001, 8, 1000, 500, 200
SD = np.array([.5,.5,.10,.10,.25])
T = np.arange(LAST+1)*DT
GROUPS = ("0L","0F","1L","1F")
PRIOR = np.ones(4)/4
BASIS = helmert(4).T / 2  # prior covariance = BASIS @ BASIS.T


def peak(a):
    return float(np.max(np.abs(a)))


class Beam:
    def __init__(self):
        i = np.arange(1,M+1)
        # Fixed-fixed elastic modes, stable hyperbolic term, derivatives in x.
        self.beta = z = np.array([brentq(lambda r: np.cos(r)-1/np.cosh(r),
                                               j*np.pi,(j+1)*np.pi,xtol=1e-14) for j in i])
        self.w = w = (z/LENGTH)**2*np.sqrt(EI/MU)
        self.gamma = .04*w[0]
        self.tau = tau = .0003*i.astype(float)**(-4)
        self.scale = np.stack([tau,tau*w],axis=1).reshape(-1)
        self.A = block_diag(*[np.array([[0,v],[-v,-self.gamma]]) for v in w])
        self.F = expm(self.A*DT)
        self.Q = np.eye(2*M)-self.F @ self.F.T
        self.chol = np.linalg.cholesky(self.Q)
        self.c = (1+np.exp(-2*z)-2*np.exp(-z)*np.cos(z))/(1-np.exp(-2*z)-2*np.exp(-z)*np.sin(z))
        self.parity = (-1.)**(i+1)
        self.norm = np.ones(M)
        grid, wt = leggauss(160)
        # Split at midpoint for reflection.
        grid = (grid+1)*LENGTH/4
        self.norm = np.sqrt((self.phi(grid)**2).T @ (wt/2))
        phi = self.phi(grid)
        self.g = (wt @ phi)*(1+self.parity)/4
        self.b = np.array([sum(p*self.phi(x) for x,p in load)/(MU*LENGTH*w**2) for load in LOADS])
        self.H = np.zeros((5,2*M))
        self.H[:,::2] = EI*np.stack([-self.phi(0,3), self.phi(LENGTH,3),self.phi(0,2),
                                      self.phi(LENGTH,2),-self.phi(LENGTH/2,2)])*tau
        self.C = np.zeros(2*M)
        self.C[::2] = 1000*tau*self.phi(LENGTH/2)
        static = check_static()
        self.base = static[:,:5]
        self.z0 = static[:,5]
        # Cross-check projections by integrating the piecewise cubic static shape.
        xg, wg = leggauss(40)
        bb=[]
        for case,load in zip(static,LOADS):
            knots = sorted({0.,LENGTH/2,LENGTH,*[x for x,p in load]})
            tot = np.zeros(M)
            for a,b in zip(knots,knots[1:]):
                x = (a+b+(b-a)*xg)/2
                sag = (case[2]*x**2/2-case[0]*x**3/6
                       +sum(p*np.maximum(x-s,0)**3/6 for s,p in load))/EI
                tot += ((wg*sag) @ self.phi(x))*(b-a)/(2*LENGTH)
            bb.append(tot)
        gram = (phi.T*(wt/4)) @ phi
        gram *= 1+np.outer(self.parity,self.parity)
        self.audit = dict(orthogonal=peak(gram-np.eye(M)),load_projection_m=peak(bb-self.b),
                          stationary=peak(self.F @ self.F.T+self.chol @ self.chol.T-np.eye(2*M)),
                          antisymmetric_mid=peak(self.phi(LENGTH/2)[1::2]))
        assert max(self.audit.values())<1e-9, self.audit

    def phi(self,x,order=0):
        z,c = self.beta,self.c
        r = np.asarray(x)[...,None]/LENGTH
        t = np.minimum(r,1-r)*z
        # cosh(t)-c*sinh(t) = (1+c)/2 exp(-t) + (1-c)/2 exp(t)
        diff = (np.cos(z)-np.sin(z)-np.exp(-z))/(1-np.exp(-2*z)-2*np.exp(-z)*np.sin(z))
        term = .5*(1+c)*(-1)**order*np.exp(-t)+diff*np.exp(t-z)
        arg = t+order*np.pi/2
        val = (term-np.cos(arg)+c*np.sin(arg))*(z/LENGTH)**order/self.norm
        sign = self.parity*(-1)**order
        return np.where(r==.5,val*(1+sign)*.5,np.where(r>.5,val*sign,val))

    def templates(self,kind,ng):
        # Exact static lift + deterministic transient in eight modes.
        z,weights = leggauss(ng)
        u = (z+1)*DT/2
        times = T[:-1,None]+u
        phase = np.minimum(1.,times/.2)
        d1 = 30*phase**2*(1-phase)**2/.2
        d2 = 60*phase*(1-phase)*(1-2*phase)/.2**2
        base_acc = np.where(times>=.2,.8*np.sin(2*np.pi*(times-.2)/.8),0.)
        rp = np.minimum(1.,T/.2)
        r = rp**3*(10-15*rp+6*rp**2) if kind=="R" else np.ones_like(T)
        # Unit acceleration input in normalized velocity coordinates.
        proj = np.zeros((M,2*M))
        proj[:,1::2] = np.diag(1/self.scale[1::2])
        kernels = np.stack([proj @ expm(self.A*(DT-v)).T for v in u])
        accel = -base_acc[:,:,None,None]*self.g
        if kind=="R":
            accel = accel-(d2+self.gamma*d1)[:,:,None,None]*self.b
        inc = np.einsum("tqjm,qmi,q->tji",accel,kernels,weights*DT/2,optimize=True)
        x = np.zeros((LAST+1,len(self.b),2*M))
        for k in range(LAST):
            x[k+1] = x[k] @ self.F.T+inc[k]
        return x @ self.H.T+r[:,None,None]*self.base, x @ self.C+r[:,None]*self.z0


def prepare(beam, group, mean_y, mean_z):
    """Whiten the four centered class signals. Reuse transforms on all paths."""
    m = 4+int(group[0])
    start = START if group[1]=="L" else 0
    H = beam.H[:m]
    R = np.diag(SD[:m]**2)
    F,C = beam.F,beam.C
    P = np.eye(2*M)
    state = np.zeros((4,2*M))
    gram = np.zeros((4,4))
    filt=[]
    for k in range(start,LAST+1):
        y0 = mean_y[k,:,:m].mean(0)
        S = H @ P @ H.T+R
        white = np.linalg.inv(np.linalg.cholesky(S)).T
        gain = np.linalg.solve(S,H @ P)
        J = np.eye(2*M)-gain.T @ H
        post = J @ P @ J.T + gain.T @ R @ gain
        innovation = mean_y[k,:,:m]-y0-state @ H.T
        state += innovation @ gain
        E = innovation @ white
        gram += E @ E.T
        # Conditional prediction = common response + branch-specific offset.
        offset = mean_z[k]-state @ C
        # LMMSE: Gaussian replacement of the one-hot load in the whitened space.
        V = BASIS @ np.linalg.solve(np.eye(3)+BASIS.T @ gram @ BASIS,BASIS.T)
        slope = V @ offset
        cov = float(C @ post @ C)
        filt.append((y0,gain,white @ E.T,np.diag(gram).copy()*.5,offset,slope,
                     cov,cov+float(offset @ slope)))
        if k==SCORE:
            diff = np.diag(gram)[:,None]+np.diag(gram)-2*gram
            dist = np.sqrt(np.maximum(diff,0))
        state = state @ F.T
        P = F @ post @ F.T + beam.Q
        P = (P+P.T)*.5
    return start,H,filt,dist


def intervals(offset,common,weights,var):
    sd = np.sqrt(var)
    def quantile(p):
        lo,hi = np.full(len(common),offset.min()-9*sd),np.full(len(common),offset.max()+9*sd)
        for _ in range(40):
            mid = .5*(lo+hi)
            less = np.sum(ndtr((mid[:,None]-offset)/sd)*weights,axis=1)<p
            lo,hi = np.where(less,mid,lo),np.where(less,hi,mid)
        return common+(lo+hi)*.5
    return quantile(.025),quantile(.975)


def evaluate(beam,transform,y,z,keep=False):
    start,H,filt,dist = transform
    n = z.shape[1]
    state = np.zeros((n,2*M))
    dot = np.zeros((n,4))
    avg = np.zeros((n,5))
    for k in range(start,len(y)):
        y0,gain,loggain,bias,offset,slope,var,linvar = filt[k-start]
        innov = y[k,:,:len(H)]-y0-state @ H.T
        state += innov @ gain
        dot += innov @ loggain
        if k>=START or k==len(y)-1:
            weights = softmax(dot-bias,axis=1)
            common = state @ beam.C
            bayes = common+weights @ offset
            lin = common+offset.mean()+dot @ slope
            v = var+np.sum(weights*(offset-weights @ offset[:,None])**2,axis=1)
            err = (bayes-z[k])**2
            elin = (lin-z[k])**2
            extra = (lin-bayes)**2
            avg += np.column_stack((err,elin,v,extra,np.full(n,linvar)))
            if k==SCORE or (len(y)<=SCORE and k==len(y)-1):
                rows = dict(y=z[k],bayes=bayes,linear=lin,risk=v,
                            m0err=err,m1err=elin,extra=extra,
                            vib=np.full(n,var),linear_risk=np.full(n,linvar))
                if keep:
                    lo,hi = intervals(offset,common,weights,var)
                    rows.update(low=lo,high=hi,cover=((lo<=z[k])&(z[k]<=hi)).astype(float))
                for j,label in enumerate("ABCD"):
                    rows["p"+label]=weights[:,j]
        state = state @ beam.F.T
    if len(y)==LAST+1:
        for j,key in enumerate(("err0_avg","err1_avg","risk_avg","extra_avg","linrisk_avg")):
            rows[key]=avg[:,j]/(LAST+1-START)
    return rows


def simulate(beam,means,kind,seed,labels,first):
    n = len(labels)
    f = beam.F.T
    # Each class/path has a separate deterministic stream, then all 4 views reuse it.
    randoms = np.stack([np.random.default_rng([seed,ord(kind),int(c),first+i//4])
                        .standard_normal((LAST+1,2*M+5)) for i,c in enumerate(labels)],axis=1)
    state = randoms[0,:,:2*M]
    y = np.empty((LAST+1,n,5))
    z = np.empty((LAST+1,n))
    for k,rv in enumerate(randoms):
        if k:
            state = state @ f + rv[:,:2*M] @ beam.chol.T
        y[k] = state @ beam.H.T+SD*rv[:,2*M:]+means[0][k,labels]
        z[k] = state @ beam.C + means[1][k,labels]
    return y,z


def batch_audit(beam,means,transforms,y,z):
    """Independent calculation from joint normal distributions, no recursion."""
    audit={}
    for group,(start,H,_,_) in transforms.items():
        m = len(H)
        last = start+24
        seq = slice(start,last+1)
        size = last-start+1
        powers = [np.linalg.matrix_power(beam.F,k) for k in range(size)]
        cov = np.block([[H @ (powers[i-j] if i>=j else powers[j-i].T) @ H.T
                         for j in range(size)] for i in range(size)])
        cov += np.diag(np.tile(SD[:m]**2,size))
        cross = np.concatenate([beam.C @ p @ H.T for p in powers[::-1]])
        signal = means[0][seq,:,:m].transpose(1,0,2).reshape(4,-1)
        observed = y[seq,:6,:m].transpose(1,0,2).reshape(6,-1)
        target = means[1][last]
        errs = observed[:,None,:]-signal
        phi = np.linalg.solve(cov,errs.reshape(-1,size*m).T).T.reshape(errs.shape)
        prob = softmax(-.5*np.sum(phi*errs,axis=-1),axis=1)
        mu = target+phi @ cross
        z0 = np.sum(prob*mu,axis=1)
        v = (beam.C @ beam.C-cross @ np.linalg.solve(cov,cross)
             +np.sum(prob*(mu-z0[:,None])**2,axis=1))
        dy = signal-signal.mean(0)
        dz = target-target.mean()
        lin = target.mean()+(observed-signal.mean(0)) @ np.linalg.solve(
            cov+dy.T @ dy/4,cross+dz @ dy/4)
        result = evaluate(beam,transforms[group],y[:last+1,:6],z[:last+1,:6])
        diff = max(peak(result["bayes"]-z0),peak(result["risk"]-v),
                   peak(result["linear"]-lin),
                   *(peak(result["p"+label]-prob[:,i]) for i,label in enumerate("ABCD")))
        audit[group+"_stacked"] = diff
        assert diff<1e-8, (group,diff)
        changed = y[:,:6].copy()
        changed[:start] = 9999
        changed[SCORE+1:] = -9999
        ref = evaluate(beam,transforms[group],y[:SCORE+1,:6],z[:SCORE+1,:6])
        check = evaluate(beam,transforms[group],changed,z[:,:6])
        delta = max(peak(check[key]-ref[key]) for key in ref)
        audit[group+"_mask"] = delta
        assert delta==0
    return audit


def compare(rows,kind):
    contrasts={}
    def add(name,values):
        contrasts[name] = values
    for name,key in (("reference","risk"),("realized","m0err"),("linear","m1err"),
                     ("reference_time","risk_avg"),("realized_time","err0_avg")):
        v = {g:rows[g][key] for g in GROUPS}
        add(name+"_full0_minus_late1",v["0F"]-v["1L"])
        add(name+"_interaction",v["0L"]-v["0F"]-v["1L"]+v["1F"])
        for a,b in (("0L","0F"),("0L","1L"),("1L","1F"),("0F","1F")):
            add(name+"_"+a+"_minus_"+b,v[a]-v[b])
            if key=="risk":
                add("nested_check_"+a+"_"+b,v[a]-v[b]-(rows[a]["bayes"]-rows[b]["bayes"])**2)
    for group,r in rows.items():
        add("excess_"+group,r["extra"])
        add("projection_check_"+group,r["m1err"]-r["risk"]-r["extra"])
    add("linear1L_minus_optimal0F",rows["1L"]["m1err"]-rows["0F"]["risk"])
    # Stratified paired bootstrap, cluster = one entire trajectory.
    matrix = np.stack(list(contrasts.values()),axis=1)
    n = len(matrix)
    rng = np.random.default_rng([27116,ord(kind)])
    boot = np.zeros((5000,matrix.shape[1]))
    for c in range(4):
        for b in range(0,5000,100):
            j = rng.integers(n//4,size=(100,n//4))
            counts = np.bincount((j+(n//4)*np.arange(100)[:,None]).ravel(),
                                 minlength=100*n//4).reshape(100,-1)
            boot[b:b+100] += counts @ matrix[c::4]/n
    bounds = np.quantile(boot,[.025,.975],axis=0)
    return [dict(kind=kind,contrast=k,delta=matrix[:,j].mean(),lo=bounds[0,j],hi=bounds[1,j])
            for j,k in enumerate(contrasts)]


def run(out,pilot):
    n,seed = (512,27101) if pilot else (4096,27113)
    t0=time.perf_counter()
    beam=Beam()
    audit=beam.audit
    dump(out/"config.json",dict(n_per_regime=n,seed=seed,bootstrap_seed=27116,bootstrap=5000,
                                dt=DT,score=SCORE,late_first=START,last=LAST,sd=SD,tau_m=beam.tau,
                                beta=beam.beta,f_hz=beam.w/(2*np.pi),gamma=beam.gamma,
                                sensor_normalized=beam.H,mid_mm=beam.C,static=check_static(),
                                forcing_quadrature=8,accel=.8,regimes=["P","R"]))
    summary,distances,paired,by_class = [],[],[],[]
    for kind in ("P","R"):
        means = beam.templates(kind,8)
        fine = beam.templates(kind,16)
        diff = max(peak(a-b) for a,b in zip(means,fine))
        audit[kind+"_quadrature"] = diff
        assert diff<1e-8,diff
        plans = {g:prepare(beam,g,*means) for g in GROUPS}
        for g,plan in plans.items():
            D = plan[-1]
            for a in range(4):
                for b in range(a+1,4):
                    distances.append(dict(kind=kind,view=g,pair="ABCD"[a]+"ABCD"[b],
                                          D=D[a,b],binary_error=ndtr(-.5*D[a,b])))
        raw={g:[] for g in GROUPS}
        rates=[]
        for start in range(0,n,256):
            labels = np.arange(256)%4
            y,z = simulate(beam,means,kind,seed,labels,start//4)
            if not start:
                audit[kind]=batch_audit(beam,means,plans,y,z)
                print(kind,"audit",audit[kind],flush=True)
            rates.append(z[SCORE+1:SCORE+101].max(0)>13.)
            for g in GROUPS:
                raw[g].append(evaluate(beam,plans[g],y,z,keep=True))
            if (start+256)%1024==0:
                print(kind,start+256,round(time.perf_counter()-t0,2),flush=True)
        rows={g:{k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
              for g,parts in raw.items()}
        audit[kind+"_event_prevalence"]=np.mean(np.concatenate(rates))
        for g,r in rows.items():
            if kind=="P":
                assert peak(r["pC"]-r["pD"])<1e-10
                if g[0]=="0":
                    assert peak(r["pA"]-r["pB"])<1e-10
            rec = dict(kind=kind,view=g,n=n,**{k:r[k].mean() for k in (
                "risk","m0err","m1err","extra","vib","linear_risk","cover",
                "err0_avg","err1_avg","risk_avg","extra_avg","linrisk_avg")},
                load=(r["risk"]-r["vib"]).mean(),width=(r["high"]-r["low"]).mean(),
                rmse0=np.sqrt(r["m0err"].mean()),rmse1=np.sqrt(r["m1err"].mean()),
                root_risk=np.sqrt(r["risk"].mean()))
            summary.append(rec)
            for c in range(4):
                by_class.append(dict(kind=kind,view=g,load="ABCD"[c],
                                     **{k:r[k][c::4].mean() for k in ("risk","m0err","m1err","extra","pA","pB","pC","pD")}))
            print(kind,g,"MSE Bayes direct LMMSE",rec["risk"],rec["m0err"],rec["m1err"],flush=True)
        np.savez_compressed(out/(kind+"_paths.npz"),load=np.arange(n)%4,
                            **{g+"_"+k:v for g,r in rows.items() for k,v in r.items()})
        paired.extend(compare(rows,kind))
    table(out/"summary.csv",summary)
    table(out/"distance.csv",distances)
    table(out/"paired.csv",paired)
    table(out/"classes.csv",by_class)
    dump(out/"audit.json",audit)

