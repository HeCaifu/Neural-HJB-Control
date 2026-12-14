"""Two numerical continuous-prior filters. Static load integrated after Kalman whitening."""
import time
from concurrent.futures import ThreadPoolExecutor
from beam_continuous import arrays
from beam_continuous_model import draw,points,D
from beam_filter import table,dump
from scipy.spatial import cKDTree
from scipy.special import ndtr,ndtri
from scipy.stats import qmc
import numpy as np


def bank(m,w,profiles):
    """Independent library. Bound ignored likelihood mass relative to the nearest template."""
    loc = profiles[:,:-1] @ m.R.T
    out = profiles @ m.o
    tree = cKDTree(loc)
    dist,index = tree.query(w,k=33)
    ds = dist**2-dist[:,:1]**2
    weights = np.exp(-.5*ds[:,:32])
    weights /= weights.sum(1,keepdims=True)
    pred = (weights*out[index[:,:32]]).sum(1)
    ess = 1/(weights**2).sum(1)
    radius = 2*np.log(len(out)/1.e-10)
    expand = np.flatnonzero(ds[:,32]<radius)
    for i in expand:
        ids = tree.query_ball_point(w[i],np.sqrt(dist[i,0]**2+radius))
        ll = -.5*((loc[ids]-w[i])**2).sum(1)
        prob = np.exp(ll-ll.max())
        prob /= prob.sum()
        pred[i] = prob @ out[ids]
        ess[i] = 1/(prob @ prob)
    return pred,ess


def truncated(u,lo,hi):
    # Reflect positive tails before subtraction to reduce cancellation.
    sgn = np.where(lo>0,-1.,1.)
    low = ndtr(np.where(sgn>0,lo,-hi))
    high = ndtr(np.where(sgn>0,hi,-lo))
    mass = np.maximum(high-low,1.e-290)
    z = sgn*ndtri(np.clip(low+mass*u,1.e-290,1-1e-15))
    return z,np.log(mass)


def propose(centre,L,U):
    """Sequentially truncated normal for three moments and free left/right nodes.
    Density correction includes truncation and the change of variables for sorted loads.
    """
    coords,eps = [],[]
    log_ratio = np.zeros(U.shape[:2])
    for k in range(3):
        loc = centre[:,k:k+1]+sum(eps[i]*L[k,i] for i in range(k))
        if k==0:
            lo,hi = -1.,1.
        if k==1:
            a = coords[0]
            lo,hi = a*a,1.
        if k==2:
            b = coords[1]
            lo,hi = -b+(a+b)**2/(1+a),b-(a-b)**2/(1-a)
        z,lmass = truncated(U[:,:,k],(lo-loc)/L[k,k],(hi-loc)/L[k,k])
        x = loc+L[k,k]*z
        bad = (x<=lo)|(x>=hi)|(hi-lo<1e-13)
        log_ratio += np.where(bad,-np.inf,lmass+.5*z*z)
        coords.append(np.where(bad,(hi+lo)/2,x))
        eps.append(z)
    a,b,c = coords
    v = (b-a*a).clip(1e-14)
    tau = c-3*b*a+2*a**3
    delta = np.hypot(tau/v,2*np.sqrt(v))
    left,right = (tau/v-delta)/2,(tau/v+delta)/2
    # In centred coordinates the two free nodes straddle the Gaussian nodes.
    u,q = U[:,:,3],U[:,:,4]
    Lx,Rz = (1+a+left).clip(1e-15),(1-a-right).clip(1e-15)
    x = left-Lx*u*u
    z = right+Rz*q*q
    den = -(v+x*z)
    y = ((x+z)*v-tau)/den.clip(1e-18)
    dx,dz = (y-x).clip(1e-18),(z-y).clip(1e-18)
    px,py,pz = (v+y*z)/(dx*(z-x)),den/(dx*dz),(v+x*y)/(dz*(z-x))
    ok = (px>0)&(py>0)&(pz>0)&(x<y)&(y<z)&(abs(px+py+pz-1)<1e-7)
    # det d(m1,m2,m3)/d(px,pz,y) = py*(z-x)*(y-x)^2*(z-y)^2.
    jac = den.clip(1e-18)*(z-x)*dx*dz
    log_ratio += np.where(ok,np.log(4*Lx*Rz*u*q/jac),-np.inf)
    s = np.stack((a+x,a+y,a+z),2)
    p = np.stack((px,py,pz),2)
    s[~ok] = 0
    p[~ok] = 0
    err = 0.
    for j,coord in enumerate(coords):
        err = max(err,float(np.max(np.where(ok,abs((p*s**(j+1)).sum(2)-coord),0))))
    return s.clip(-1,1),p,log_ratio,err


def interpolator(m):
    # Only the small transient terms and static target are interpolated.
    # The three moments used in the sharp part of the likelihood are recomputed.
    size = 65536
    grid = points(m.b,np.linspace(-1,1,size+1))
    def compute(s,p):
        u = (s+1)*(size/2)
        ids = np.minimum(u.astype(int),size-1)
        frac = u-ids
        h = np.zeros((*s.shape[:-1],D+1))
        for k in range(3):
            i,w = ids[:,:,k],frac[:,:,k,None]
            h += p[:,:,k,None]*((1-w)*grid[i]+w*grid[i+1])
        h[:,:,:3] = np.stack([(p*s**j).sum(2) for j in (1,2,3)],2)
        return h
    return compute


def adaptive(m,w,X,N,seed,report):
    inv = np.linalg.inv(m.R[:3,:3])
    L = np.linalg.cholesky(inv @ inv.T)
    expected = m.mu+X @ (m.T.T @ m.R @ m.cov[:-1])
    centre = (w[:,:3]-expected[:,3:-1] @ m.R[:3,3:].T) @ inv.T
    # A randomized shift per history preserves coupling for the N/2 and N comparison.
    sequence = qmc.Sobol(5,scramble=True,seed=seed).random_base2(int(np.log2(N)))
    rng = np.random.default_rng(seed+1000)
    g = interpolator(m)
    blocks = []
    report.update(max_moment_error=0.,lookup_error=0.)
    for start in range(0,len(w),max(1,65536//N)):
        sl = slice(start,start+max(1,65536//N))
        U = ((sequence[None,:,:]+rng.random((len(w[sl]),1,5)))%1.).clip(1e-12,1-1e-12)
        nodes,p,ratio,err = propose(centre[sl],L,U)
        h = g(nodes,p)
        report["max_moment_error"] = max(err,report["max_moment_error"])
        if start==0:
            exact = (points(m.b,nodes[:4])*p[:4,:,:,None]).sum(2)
            delta = exact-h[:4]
            report["lookup_error"] = max(float(abs(delta[:,:,:-1] @ m.R.T).max()),
                                         float(abs(delta @ m.o).max()))
        residual = h[:,:,:-1] @ m.R.T-w[sl,None,:]
        logw = -.5*np.sum(residual**2,2)+ratio
        offset = h @ m.o
        cols = []
        for n in (N//2,N):
            l = logw[:,:n]
            assert np.all(np.isfinite(l.max(1))),start
            a = np.exp(l-l.max(1,keepdims=True))
            a /= a.sum(1,keepdims=True)
            cols.extend(((a*offset[:,:n]).sum(1),1/(a*a).sum(1)))
        blocks.append(np.column_stack(cols))
    return np.concatenate(blocks)


def run(m,args):
    pilot = args.stage=="pilot"
    names = ["valid"] if pilot else ["test","fresh"]
    base = draw(m.b,np.random.default_rng(27221),131072)[0]
    rows = []
    for name in names:
        data = arrays(args.data/(name+".npz"))
        x = data["x"][:512] if pilot else data["x"]
        w = data["w"][:len(x)]
        target = data["target"][:len(x)]
        pred = {}
        def add(key,v,ess,seconds):
            pred[key] = v
            pred[key+"_ess"] = ess
            row = dict(split=name,method=key,count=len(v),rmse=np.sqrt(np.mean((v-target)**2)),
                       ess_min=ess.min(),ess_p01=np.quantile(ess,.01),ess_p05=np.quantile(ess,.05),
                       ess_median=np.median(ess),ess_lt10=np.mean(ess<10),seconds=seconds)
            rows.append(row)
            print(name,key,np.round([row[k] for k in ("rmse","ess_min","ess_p05","ess_median","seconds")],5),flush=True)
        for n in (65536,131072):
            tic = time.perf_counter()
            estimate,ess = bank(m,w,base[:n])
            add(f"bank{n}",estimate,ess,time.perf_counter()-tic)
        N = 2048
        report = {}
        def one(seed):
            tic = time.perf_counter()
            audit = {}
            a = adaptive(m,w,x,N,seed,audit)
            return seed,a,audit,time.perf_counter()-tic
        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = list(pool.map(one,(27222,27223)))
        for j,(seed,a,audit,elapsed) in enumerate(runs):
            report[str(seed)] = audit
            add(f"is{N//2}_{j}",a[:,0],a[:,1],elapsed)
            add(f"is{N}_{j}",a[:,2],a[:,3],elapsed)
        pred["adaptive"] = .5*(pred[f"is{N}_0"]+pred[f"is{N}_1"])
        low = np.minimum(pred[f"is{N}_0_ess"],pred[f"is{N}_1_ess"])<32
        report["low_count"] = int(low.sum())
        pred["refined"] = pred["adaptive"].copy()
        if low.any():
            tail = {}
            high = adaptive(m,w[low],x[low],16384,27224,tail)
            pred["refined"][low] = high[:,2]
            report["refined"] = dict(seed=27224,n=16384,checks=tail,
                median_ess=np.median(high[:,3]),min_ess=np.min(high[:,3]),
                below10=int(np.sum(high[:,3]<10)),
                rms_shift=np.sqrt(np.mean((pred["adaptive"][low]-high[:,2])**2)))
        for key,a,b in [("bank","bank65536","bank131072"),("double",f"is{N//2}_0",f"is{N}_0"),
                        ("independent",f"is{N}_0",f"is{N}_1")]:
            report[key+"_rms_shift"] = np.sqrt(np.mean((pred[a]-pred[b])**2))
        print(report,flush=True)
        np.savez_compressed(args.out/(name+".npz"),**pred)
        dump(args.out/(name+"_audit.json"),report)
        table(args.out/"summary.csv",rows)

