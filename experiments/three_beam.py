"""Branch-dependent risk Bellman approximations and a matched MPC."""
from three_models import *
from beam_exit import Steps, vec, model
from lift_hybrid import Plan
from scipy.special import ndtr
from torch import nn


def fit(a,d,r,b):
    seed=a.seed+23*r+13*d
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    n=8192
    x=rng.normal(size=(n,d))*b.sig*.46*b.sample_scale
    bank=[]
    for k in range(b.N):
        z=x.copy()
        z[n//2:]=rng.normal(size=(n//2,d))*b.sig*.72*b.sample_scale
        ratio=(z@b.C.T/b.edges[k]).max(axis=1)
        z[ratio>=1]*=(rng.uniform(.66,.999,(ratio>=1).sum())/ratio[ratio>=1])[:,None]
        bank.append(z)
        u=np.clip(-x@b.K[k]+rng.normal(size=n)*.24,-b.cap,b.cap)
        x=x@b.F.T+u[:,None]*b.D+rng.normal(size=x.shape)@np.linalg.cholesky(b.W).T
    step=Steps(b,64,17,seed+2300)
    step.bounds=vec(b.fine)
    net=[None]*(b.N+1)
    path=(a.weights or a.out)/f'm{d}_r{r}.npz'
    if a.weights:
        with np.load(path) as arr:
            for k in range(b.N):
                f=model(64,d)
                f.load_state_dict({s:vec(arr[f'{k}_{s}']) for s in f.state_dict()})
                net[k]=f.eval()
        return net
    start=time.perf_counter()
    raw={}
    for k in reversed(range(b.N)):
        x=vec(bank[k])
        y=step.policy(k,x,net[k+1])[:,0]
        x=x/b.sig
        f=model(64,d)
        opt=torch.optim.Adam(f.parameters(),lr=.006,fused=True)
        for i in range(500):
            opt.param_groups[0]['lr']=.0003+.0057*.5*(1+np.cos(np.pi*i/500))
            ids=torch.randint(n,(768,),device='cuda')
            loss=nn.functional.binary_cross_entropy_with_logits(f(x[ids])[:,0],y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net[k]=f.eval()
        for s,w in f.state_dict().items():raw[f'{k}_{s}']=w.cpu().numpy()
    assert all(np.isfinite(v).all() for v in raw.values())
    np.savez_compressed(path,**raw)
    print('fit',d,r,round(time.perf_counter()-start,2),flush=True)
    return net


class Risk:
    def __init__(self,a,d):
        self.d=d
        self.b=[route(d,i) for i in range(3)]
        self.net=[fit(a,d,i,b) for i,b in enumerate(self.b)]
        self.steps=[]
        for i,b in enumerate(self.b):
            q=Steps(b,128,25,51008)
            q.bounds=vec(b.fine)
            self.steps.append(q)
        self.hold=Steps(self.b[0],128,25,74188)
        self.hold.bounds[:]=.24

    @torch.no_grad()
    def fork(self,x,wait):
        x=vec(x[:,:self.d])
        risks=torch.stack([q.policy(0,x,f[1])[:,0] for q,f in zip(self.steps,self.net)],1)
        uh=torch.zeros(len(x),device='cuda')
        if wait:
            def nxt(z):
                return torch.stack([f[0](z) for f in self.net],1).amin(1)
            h=self.hold.policy(0,x,nxt)
            risks=torch.cat((risks,h[:,:1]),1)
            uh=h[:,1]
        return risks.cpu().numpy(),uh.cpu().numpy()

    @torch.no_grad()
    def action(self,r,k,x):
        return self.steps[r].policy(k,vec(x[:,:self.d]),self.net[r][k+1])[:,1].cpu().numpy()


class Cov:
    def __init__(self,d,factor):
        self.d=d
        self.entries={}
        self.factor=factor
        self.worst=0.
        for wait in (0,1):
            for r in range(3):
                b=route(d,r,wait)
                plans=[]
                for k in (range(1) if wait else range(b.N)):
                    p=Plan(b,k,b.N,'cov',np.full(b.N,1.1),None)
                    p.H/=factor
                    p.L/=factor
                    plans.append(p)
                self.entries[r,wait]=(b,plans)

    def opt(self,p,x):
        u=p.opt(x,audit=True)
        self.worst=max(self.worst,p.worst)
        return u

    def score(self,r,wait,x):
        # Restore terms independent of u, since different routes have different durations.
        b,ps=self.entries[r,wait]
        u=self.opt(ps[0],x)
        cost=(u*u).sum(1)*.5*b.h*.12/self.factor
        S=np.zeros_like(b.F)
        for j in range(b.N):
            F=b.F-np.outer(b.D,b.K[j])
            S=F@S@F.T+b.W
            x=x@b.F.T+u[:,j,None]*b.D
            y=x@b.C.T-b.edges[j+1]
            sd=np.sqrt(np.diag(b.C@S@b.C.T))
            z=y/sd
            second=(y*y+sd*sd)*ndtr(z)+y*sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
            w=b.weights[j+1]
            Q=b.Q*w+(b.G if j+1==b.N else 0)
            cost+=48*w*second.sum(1)+.5*((x*(x@Q)).sum(1)+np.trace(Q@S))/self.factor
        return cost,u[:,0]

    def fork(self,x,wait):
        ans=[self.score(r,h,x[:,:self.d]) for h in range(1+int(wait)) for r in range(3)]
        s,u=map(np.column_stack,zip(*ans))
        if wait:
            j=3+s[:,3:].argmin(1)
            return np.column_stack((s[:,:3],s[np.arange(len(s)),j])),u[np.arange(len(x)),j]
        return s,np.zeros(len(x))

    def action(self,r,k,x):
        return self.opt(self.entries[r,0][1][k],x[:,:self.d])[:,0]


def simulate(a,plant,noise,x0,ctrl,name,kind,forced=None,random_rate=.5):
    n=len(x0)
    rng=np.random.default_rng(8809)
    x=x0.copy()
    routeid=np.full(n,-1,dtype=int)
    hold=np.zeros(n,dtype=bool)
    peak=np.zeros(n)
    us=np.zeros((n,17))
    calls=np.zeros(n)
    eight=np.zeros(n)
    scores=np.zeros((n,4))
    def decide(idx,wait):
        if forced is not None:
            routeid[idx]=forced
            return np.zeros(len(idx))
        d=8 if kind=='8' else 4
        if kind=='mpc':d=8
        s,u=ctrl[d].fork(x[idx],wait)
        high=np.full(len(idx),d==8)
        if kind in ['adaptive','random']:
            order=np.sort(s,axis=1)
            high=(order[:,1]-order[:,0]<.015)|(order[:,0]>.08)
            if kind=='random':
                high=rng.random(len(idx))<random_rate
            if high.any():s[high],u[high]=ctrl[8].fork(x[idx[high]],wait)
        if wait:
            scores[idx]=s
            if name=='depart':s[:,3]=np.inf
            if name=='same_speed':s[:,[0,3]]=np.inf
            if name=='same_road':s[:,2:]=np.inf
        eight[idx]+=high
        calls[idx]+=1
        routeid[idx]=s.argmin(1)
        return u
    first=decide(np.arange(n),True)
    hold=routeid==3
    for t in range(17):
        if t==1 and hold.any():decide(np.where(hold)[0],False)
        u=np.zeros(n)
        threshold=np.full((n,8,4),np.inf)
        if t==0:
            u[hold]=first[hold]
            threshold[hold]=.24
        for r,(_,steps) in enumerate(PROFILES):
            for w in (0,1):
                k=t-w
                if k<0 or k>=steps:continue
                ids=np.flatnonzero((routeid==r)&(hold==w))
                if not len(ids):continue
                threshold[ids]=routes[r].fine[k].reshape(8,4)
                if kind in ('adaptive','random'):
                    if kind=='adaptive':
                        with torch.no_grad():
                            high=ctrl[4].net[r][k](vec(x[ids,:4]/plant.sig)).sigmoid().cpu().numpy().ravel()>.035
                    else:high=rng.random(len(ids))<random_rate
                    for d,mask in [(4,~high),(8,high)]:
                        ii=ids[mask]
                        if len(ii):u[ii]=ctrl[d].action(r,k,x[ii])
                    eight[ids]+=high
                else:
                    d=4 if kind=='4' else 8
                    u[ids]=ctrl[d].action(r,k,x[ids])
                    eight[ids]+=d==8
                calls[ids]+=1
        assert np.isfinite(u).all() and np.abs(u).max()<=1.100001
        u=u.clip(-1.1,1.1)
        us[:,t]=u
        for i in range(8):
            x=x@plant.Fs.T+u[:,None]*plant.Ds+noise[t*8+i]
            peak=np.maximum(peak,(x@plant.C.T-threshold[:,i]).max(1))
    steps=np.array([v for _,v in PROFILES])[routeid]+hold
    assert np.all(steps<=18) and (routeid<3).all()
    raw=dict(hit=(peak>0).astype(float),peak=peak,route=routeid,wait=hold,steps=steps,
             effort=.15*.06*(us*us).sum(1),actions=us,eight=eight,calls=calls,scores=scores)
    np.savez_compressed(a.out/(name+'.npz'),**raw)
    out=dict(method=name,hit=raw['hit'].mean(),effort=raw['effort'].mean(),steps=steps.mean(),
             wait=hold.mean(),a16=(routeid==0).mean(),a12=(routeid==1).mean(),b15=(routeid==2).mean(),
             eight=eight.sum()/calls.sum(),worst=getattr(ctrl.get(8),'worst',0.))
    print(out,flush=True)
    return out


def run(a):
    global routes
    routes=[route(8,r) for r in range(3)]
    b=ModalBeam(64)
    b.N=21
    w=b.noise(a.paths,a.test)
    x=np.zeros((a.paths,64))
    for k in range(4):
        u=np.clip(-x@b.K[k],-b.cap,b.cap)
        for j in range(8):x=x@b.Fs.T+u[:,None]*b.Ds+w[8*k+j]
    # Start only from states safe on both route entrances. Keep the mask for audit.
    keep=(x@b.C.T<=np.minimum(routes[0].edges[0],routes[2].edges[0])).all(1)
    x=x[keep]
    w=w[32:,keep]
    np.savez_compressed(a.out/'start.npz',keep=keep,x=x)
    write_json(a.out/'input.json',dict(n=len(x),hash=hashlib.sha256(w.tobytes()).hexdigest()))
    rows=[]
    if a.task=='beammpc':
        for factor in [30,300]:
            ctrl={8:Cov(8,factor)}
            rows.append(simulate(a,b,w,x,ctrl,f'cov{factor}','mpc'))
            save(a.out/'results.csv',rows)
    else:
        torch.set_float32_matmul_precision('highest')
        ctrl={d:Risk(a,d) for d in [4,8]}
        for kind in ['4','8','adaptive','random']:
            rows.append(simulate(a,b,w,x,ctrl,kind,kind,random_rate=.443 if a.weights else .50))
            save(a.out/'results.csv',rows)
        if a.weights:
            for tag in ['depart','same_speed','same_road']:
                rows.append(simulate(a,b,w,x,ctrl,tag,'8'))
                save(a.out/'results.csv',rows)
        for r in range(3):
            rows.append(simulate(a,b,w,x,ctrl,f'fixed{r}','8',r))
            save(a.out/'results.csv',rows)
