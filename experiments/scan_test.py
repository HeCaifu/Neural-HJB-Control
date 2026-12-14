import numpy as np
import time
from scan import s,stats

def evaluate(a):
    n,b,d=a.n,a.paths,a.d
    rng=np.random.default_rng(a.seed)
    sub=8
    start=rng.normal(0,s.SD0,(b,d))
    inc=rng.normal(0,a.noise*np.sqrt(s.H/sub),(n,sub,b,d))
    plans={}
    setup={}
    for k in range(1,a.max_plan+1):
        t=time.perf_counter()
        plans[k]=s.plan_tables(k,a.noise)
        setup[k]=time.perf_counter()-t
    # For stress tests freeze the neural continuation. Recalculate the known first stage.
    nets={}
    for seed in a.seeds:
        t=time.perf_counter()
        nets[seed]=s.load(a.out/f"net{seed}.npz",n,a.noise)
        setup["net"+str(seed)]=time.perf_counter()-t
    def policy(key,x,k):
        if key=="track": return np.clip(np.rint(-x/s.STEP),-1,1)*s.STEP
        if key.startswith("mpc"):
            return s.mpc(x,plans[min(k,int(key[3:]))])
        if key.startswith("grad"):
            return -np.sign(s.valgrad(x,nets[int(key[4:])][k])[1])*s.STEP
        return s.choose(x,nets[int(key[3:])][k])[1]
    methods=["track"]+["mpc"+str(k) for k in plans]+["net"+str(i) for i in nets]+["grad"+str(a.seeds[0])]
    output={}
    pairs={}
    raw={}
    trace={}
    for key in methods:
        wall=time.perf_counter()
        x=start.copy()
        y=np.zeros((b,4))
        disordered=np.zeros(b,dtype=bool)
        peak=0.
        trace[key]=[x[0].tolist()]
        for j in range(n):
            u=np.concatenate([policy(key,x[r:r+128],n-j) for r in range(0,b,128)])
            assert np.isin(u,s.ACTIONS).all()
            y[:,3]+=np.abs(u).sum(1)
            for r in range(sub):
                x+=inc[j,r]+u/sub
                trace[key].append(x[0].tolist())
                area=s.geometric(x)*s.DS
                y[:,1]+=area/sub
                disordered|=(np.diff(x,axis=1)<-s.PITCH).any(1)
                peak=max(peak,np.abs(x).max())
            y[:,0]+=area
            y[:,2]+=s.surrogate(x)*s.DS
        raw[key]=y
        rec=output[key]=dict(endpoint=stats(y[:,0]),fine=stats(y[:,1]),proxy=stats(y[:,2]),
                             travel=stats(y[:,3]),p95_area=float(np.percentile(y[:,1],95)),
                             proxy_max_diff=float(abs(y[:,0]-y[:,2]).max()),peak=float(peak),
                             broken=int(disordered.sum()),runtime=time.perf_counter()-wall)
        print(key,rec["endpoint"],rec["fine"],rec["travel"],rec["runtime"],flush=True)
        if a.noise==1.:
            tm=[]
            for i in range(448):
                xx=start[i%b:i%b+1]
                t=time.perf_counter_ns()
                policy(key,xx,n-i%n)
                if i>=48:tm.append((time.perf_counter_ns()-t)/1000)
            rec["latency_us"]=np.percentile(tm,[50,95]).tolist()
    for key in raw:
        for base in methods:
            if base!=key and (key.startswith("net") or key==methods[-1] or base=="track"):
                pairs[key+"-"+base]=[stats(o) for o in (raw[key]-raw[base]).T]
    pred={seed:stats(s.DS*s.choose(start,tab[n])[0]-raw["net"+str(seed)][:,0]) for seed,tab in nets.items()}
    return dict(methods=output,pairs=pairs,precompute=setup,predicted_minus_observed=pred,example=trace)
