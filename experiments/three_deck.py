"""Deck landing with finite energy. Independent semi-Lagrangian reference, branch regressors."""
from three_models import *
from scipy.signal import fftconvolve
from scipy.ndimage import map_coordinates
from torch import nn


def touch(x,w,m=18):
    # Conditional normal integral over final relative velocity window.
    F,D,S=deck()
    z,weight=np.polynomial.legendre.leggauss(m)
    mw=F[1,1]*w
    var=S[1,1]
    std=np.sqrt(S[0,0]-S[0,1]**2/var)
    fail=[]
    for u in U:
        me=x+F[0,1]*w+D[0]*u
        ok=0.
        for y,g in zip(z,weight):
            dw=u+W*y-mw
            mu=me+S[0,1]/var*dw
            pr=ndtr((E-mu)/std)-ndtr((-E-mu)/std)
            ok+=W*g*pr*np.exp(-.5*dw**2/var)/np.sqrt(2*np.pi*var)
        fail.append(1-ok)
    return np.stack(fail,-1)


class Grid:
    def __init__(self,dx):
        self.dx=dx
        self.side=np.array([5.6,3.6])
        axes=[np.linspace(-s,s,1+round(2*s/dx)) for s in self.side]
        self.shape=tuple(map(len,axes))
        X,V=np.meshgrid(*axes,indexing='ij')
        self.center=tuple(s//2 for s in self.shape)
        self.K={}
        mark=time.perf_counter()
        self.touch=touch(axes[0][:,None],axes[1][None,:])
        assert self.touch.min()>-1e-8 and self.touch.max()<=1+1e-8
        for h in (1,2):
            F,D,S=deck(h*DELTA)
            size=np.ceil(7*np.sqrt(np.diag(S))/dx).astype(int)
            z=np.stack(np.meshgrid(*[np.arange(-k,k+1)*dx for k in size],indexing='ij'),-1)
            kernel=np.exp(-.5*((z@np.linalg.inv(S))*z).sum(2))
            coords=np.stack([(X+F[0,1]*V+self.side[0])/dx,(F[1,1]*V+self.side[1])/dx])
            self.K[h]=(coords,kernel/kernel.sum())
        H=[np.ones(self.shape)]
        L=[np.ones(self.shape)]
        self.Q=[None]
        for n in range(1,BUDGET+1):
            wait=self.apply(H[-1],1)
            enter=self.apply(L[-1],1)
            again=self.apply(H[n-2],2) if n>=2 else np.ones((*self.shape,1))
            q=np.concatenate((wait,enter,self.touch,again),axis=-1)
            H.append(q[:,:,:10].min(-1))
            L.append(q[:,:,10:].min(-1))
            self.Q.append(q.astype('f'))
        assert np.allclose(H[1],1,atol=1e-10)
        assert np.allclose(L[1],self.touch.min(-1),atol=1e-9)
        assert np.max(np.diff(np.stack(H),axis=0))<2e-6
        self.h0=[float(z[self.center]) for z in H]
        self.seconds=time.perf_counter()-mark

    def apply(self,value,h):
        coords,kernel=self.K[h]
        # Outside the numerical domain set the failure value to one.
        conv=1-fftconvolve(1-value,kernel,mode='same')
        ans=[]
        for u in (U if h==1 else [0.]):
            shifted=coords.copy()
            shifted[0]+=h*DELTA*u/self.dx
            ans.append(map_coordinates(conv,shifted,order=1,mode='constant',cval=1.).clip(0,1))
        return np.stack(ans,-1)

    def at(self,n,x):
        s=((x+self.side)/self.dx).T
        return np.stack([map_coordinates(q,s,order=1,mode='constant',cval=1.) for q in self.Q[n].transpose(2,0,1)],1)


def features(n,x):
    return torch.tensor(np.column_stack((x,np.tile(np.eye(BUDGET)[n-1],(len(x),1)))),dtype=torch.float32)


def gap(q):
    g1=abs(q[:,:5].min(1)-q[:,5:10].min(1))
    g2=abs(q[:,10:15].min(1)-q[:,15])
    return np.where(q[:,:10].min(1)<.97,g1,1.),np.where(q[:,10:].min(1)<.97,g2,1.)


def sample(grid,seed,focus):
    rng=np.random.default_rng(seed+111)
    xs,ys=[],[]
    for n in range(1,BUDGET+1):
        cand=rng.uniform(-1.7,1.7,(8192,2))
        q=grid.at(n,cand)
        ids=np.arange(1024)
        if focus and n>=3:
            hg,lg=gap(q)
            # Target samples near either mode boundary, with no reuse of base points.
            h=np.flatnonzero((hg<.04)&(np.arange(len(q))>=1024))
            l=np.flatnonzero((lg<.04)&(np.arange(len(q))>=1024))
            for i,c in enumerate((h,l)):
                if len(c)>=256:
                    ids[512+256*i:768+256*i]=rng.choice(c,256,replace=False)
        xs.append(features(n,cand[ids]))
        ys.append(torch.tensor(q[ids]))
    return torch.cat(xs),torch.cat(ys)


def fit(a,grid,seed,focus):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(2+BUDGET,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,16))
    x,y=sample(grid,seed,focus)
    optimizer=torch.optim.Adam(net.parameters(),lr=.004)
    iters=a.train or 3600
    for i in range(iters):
        optimizer.param_groups[0]['lr']=.0001+.0039*.5*(1+np.cos(np.pi*i/iters))
        ids=torch.randint(len(x),(384,))
        pred=net(x[ids])
        loss=nn.functional.binary_cross_entropy_with_logits(pred,y[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    np.savez_compressed(a.out/f'{seed}_{int(focus)}.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    @torch.no_grad()
    def call(n,x):
        return net(features(n,x)).sigmoid().numpy()
    return call


def probes(grid,fn):
    rng=np.random.default_rng(1291)
    stats=[]
    for n in range(2,BUDGET+1):
        x=rng.uniform(-1.5,1.5,(3072,2))
        q=grid.at(n,x)
        y=fn(n,x)
        for j,(r,s,amb) in enumerate([(q[:,:10],y[:,:10],gap(q)[0]),(q[:,10:],y[:,10:],gap(q)[1])]):
            if j==1 and n<4:continue
            near=amb<.04
            true=r.argmin(1)
            chose=s.argmin(1)
            regret=r[np.arange(len(x)),chose]-r.min(1)
            stats.append([abs(r-s).mean(),regret.mean(),regret[near].sum(),near.sum(),
                          np.sum((true[near]//5)!=(chose[near]//5))])
    arr=np.array(stats)
    return dict(mae=arr[:,0].mean(),regret=arr[:,1].mean(),near_regret=arr[:,2].sum()/arr[:,3].sum(),
                near_switch_error=arr[:,4].sum()/arr[:,3].sum())


def noise(seed,n):
    rng=np.random.default_rng(seed)
    x=rng.uniform([-.75,-.85],[.75,.85],(n,2))
    inc=rng.normal(size=(BUDGET,n,2))@np.linalg.cholesky(deck()[2]).T
    return x,inc


def simulate(data,call,ban=False,threshold=None):
    init,w=data
    x=init.copy()
    n=len(x)
    busy=np.zeros(n,int)
    low=np.zeros(n,bool)
    done=np.zeros(n,bool)
    hit=np.ones(n)
    time_used=np.full(n,BUDGET)
    retry=np.zeros(n)
    entered=np.zeros(n)
    F,D,_=deck()
    outside=0
    for t in range(BUDGET):
        left=BUDGET-t
        act=np.zeros(n)
        land=np.zeros(n,bool)
        ready=(~done)&(busy==0)
        high=ready&~low
        short=ready&low
        outside+=int(np.sum(ready&(abs(x)>[5.6,3.6]).any(1)))
        for final,mask in enumerate((high,short)):
            ids=np.flatnonzero(mask)
            if not len(ids):continue
            z=x[ids]
            if threshold is None:
                q=call(left,z)
                if final:
                    last=15 if ban or left<4 else 16
                    choice=q[:,10:last].argmin(1)
                else:
                    choice=q[:,:10].argmin(1)
                    if left==2:choice=q[:,5:10].argmin(1)+5
            else:
                # Greedy tracking in the high phase. Use a predicted touchdown
                # probability threshold to enter, then reassess before commitment.
                if not final:
                    y=(z@F.T)[:,None,:]+U[None,:,None]*D
                    idx=((y[:,:,0]/E)**2+((U[None,:]-y[:,:,1])/W)**2).argmin(1)
                    mu=y[np.arange(len(ids)),idx]
                    ok=1-touch(mu[:,0],mu[:,1]).min(1)
                    choice=idx+5*((ok>=threshold)|(left<=2))
                else:
                    fail=touch(z[:,0],z[:,1])
                    choice=fail.argmin(1)
                    choice[(1-fail.min(1)<threshold)&(left>=4)]=5
            if final:
                go=ids[choice==5]
                land[ids[choice!=5]]=True
                act[ids[choice!=5]]=U[choice[choice!=5]]
                retry[go]+=1
                low[go]=False
                busy[go]=2
            else:
                act[ids]=U[choice%5]
                low[ids]=choice>=5
                entered[ids[choice>=5]]+=1
        x=x@F.T+act[:,None]*D+w[t]
        ok=(abs(x[:,0])<=E)&(abs(act-x[:,1])<=W)
        hit[land]=~ok[land]
        time_used[land]=t+1
        done|=land
        busy=np.maximum(busy-1,0)
    assert np.all(done) and (entered==retry+1).all()
    return dict(hit=hit,retry=retry,steps=time_used,go=(retry>0).astype(float)),outside


def run(a):
    # Compare touchdown integration and check the symmetric aligned state.
    x=np.linspace(-1,1,101)
    np.testing.assert_allclose(touch(x,x),touch(x,x,48),atol=1.e-7)
    np.testing.assert_allclose(touch(x,x),touch(-x,-x)[:,::-1],atol=1.e-11)
    data=noise(a.test,a.paths)
    rows=[]
    def evaluate(tag,fn,**kw):
        raw,outside=simulate(data,fn,**kw)
        np.savez_compressed(a.out/(tag+'.npz'),**raw)
        row=dict(method=tag,**{k:v.mean() for k,v in raw.items()},outside=outside)
        rows.append(row)
        print(row,flush=True)
        save(a.out/'results.csv',rows)
    meta={}
    for dx in [.08,.04,.02]:
        grid=Grid(dx)
        tag='grid'+str(round(100*dx))
        meta[tag]=dict(seconds=grid.seconds,h0=grid.h0,mean_value=float(grid.at(BUDGET,data[0])[:,:10].min(1).mean()))
        evaluate(tag,grid.at)
        write_json(a.out/'grid.json',meta)
    # Independent no-retry optimum: replace the low-stage option by forced landing
    # and recompute both sets of values (no use of a continuation that assumes retries).
    alt=Grid(.04)
    H=L=np.ones(alt.shape)
    for n in range(1,BUDGET+1):
        q=np.concatenate((alt.apply(H,1),alt.apply(L,1),alt.touch,np.ones((*alt.shape,1))),axis=-1)
        alt.Q[n]=q.astype('f')
        H=q[:,:,:10].min(-1)
        L=q[:,:,10:].min(-1)
    evaluate('no_retry',alt.at,ban=True)
    test=noise(66123,4096)
    cand=[]
    for th in [0.,.35,.55,.70,.82,.92]:
        r,_=simulate(test,None,threshold=th)
        cand.append((float(r['hit'].mean()),th))
    th=min(cand)[1]
    meta['threshold_cal']=cand
    write_json(a.out/'grid.json',meta)
    evaluate('threshold',None,threshold=th)
    stats=[]
    for seed in (a.seed,227,331):
        for focus in [False,True]:
            mark=time.perf_counter()
            fn=fit(a,grid,seed,focus)
            tag=('edge' if focus else 'uniform')+str(seed)
            stats.append(dict(method=tag,train_seconds=time.perf_counter()-mark,**probes(grid,fn)))
            save(a.out/'probe.csv',stats)
            evaluate(tag,fn)
