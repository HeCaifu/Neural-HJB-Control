"""Finite tree reference, feedback evaluation, and neural compression of branch values."""
from three_models import *
import itertools
from torch import nn


def schedules(t=0,l=0,j=0):
    if t==MOVE:return [(0,0)]
    return [(u,)+v for u in moves(t,l,j) for v in schedules(t+1,l+2*j+u,j+u)]


P=np.array(schedules())
SH=np.array(list(itertools.product([-1,1],repeat=STEPS)))
# Each parent has up to three actions. Infeasible slots indexed by -1 are masked.
TREE=[]
for t in range(MOVE):
    pref=np.unique(P[:,:t],axis=0) if t else np.zeros((1,0),int)
    nxt=np.unique(P[:,:t+1],axis=0)
    child=np.full((len(pref),3),-1)
    g=[]
    plan2=[]
    for i,row in enumerate(pref):
        ids=np.flatnonzero((nxt[:,:t]==row).all(1))
        child[i,nxt[ids,-1]+1]=ids
        ps=np.flatnonzero((P[:,:t]==row).all(1))
        plan2.append(ps)
        j=row.sum()
        l=2*row.cumsum().sum()-j
        g.append([t/8,l/GOAL,j/2])
    TREE.append((pref,child,np.array(g),plan2))
assert np.array_equal(P[:,:MOVE],nxt)
assert len(P)==20


def build(seed,n,reference=True):
    rng=np.random.default_rng(seed)
    L=rng.uniform(.085,.14,n)
    h=rng.uniform(.05,.09,n)
    z=rng.uniform(.04,.09,n)
    c=rng.uniform(.0084,.0114,n)
    aa,bb,cc,dd,beta=cups(L,h,z)
    # Linear response to one unit of effective acceleration at each step.
    q=np.zeros((n,STEPS))
    v=np.zeros_like(q)
    s=[]
    state=[]
    for t in range(STEPS):
        state.append(np.stack([q,v],1))
        r=beta[:,None]*(np.arange(STEPS)==t)
        for _ in range(4):
            q,v=aa[:,None]*(q+r)+bb[:,None]*v-r,cc[:,None]*(q+r)+dd[:,None]*v
            s.append(q)
    Z=(np.stack(s,1)/c[:,None,None]).reshape(-1,STEPS)
    Y=JOLT*SH@Z.T
    m=A0*P@Z.T
    # All terminal losses include all earlier crossings, hence the prefix
    # recursion can average leaves without assuming that a spill is reversible.
    leaf=np.array([np.max(abs(Y+mu),axis=1)>1 for mu in m],float)
    # Independent recursion check for one leaf
    qq=vv=np.zeros(n)
    mx=0.
    for u,shock in zip(P[5],SH[77]):
        r=beta*(A0*u+JOLT*shock)
        for _ in range(4):
            qq,vv=aa*(qq+r)+bb*vv-r,cc*(qq+r)+dd*vv
            mx=max(mx,np.max(abs(qq/c)))
    np.testing.assert_allclose(mx,np.max(abs(Y[77]+m[5])),atol=1e-10)
    v=leaf.reshape(len(P),2**MOVE,-1).mean(2) if reference else None
    options=[]
    par=np.stack([(L-.1125)/.0275,(h-.07)/.02,(z-.065)/.025,(c-.0099)/.0015],1)
    for t in reversed(range(MOVE)):
        pref,child,g,plan2=TREE[t]
        count=2**t
        possible=(child>=0)
        multi=np.flatnonzero(possible.sum(1)>1)
        if reference:
            val=v.reshape(len(v),count,2).mean(-1)[child].transpose(0,2,1)
            val=np.where(possible[:,None,:],val,2.)
            v=val.min(-1)
        if len(multi):
            zn=SH[::2**(STEPS-t),:t]
            acc=A0*pref[multi,None,:]+JOLT*zn[None,:,:]
            cur=(np.einsum('pat,ijt->paij',acc,state[t][:,:,:t]) if t
                 else np.zeros((len(multi),count,n,2)))
            cur[:,:,:,0]/=c
            cur[:,:,:,1]/=(c*np.sqrt(G*np.pi/L*np.tanh(np.pi*h/L)))
            features=np.concatenate([np.broadcast_to(par,cur.shape[:-1]+(4,)),cur,
                                     np.ones(cur.shape[:-1]+(1,))],axis=-1)
            padded=np.zeros((len(multi),count,8,7),np.float32)
            padded[:,:,:n,:]=features
            glob=np.repeat(g[multi],count,axis=0)
            inputs=np.column_stack((glob,padded.reshape(len(glob),-1))).astype('f')
            target=val[multi].reshape(-1,3).astype('f') if reference else np.repeat(possible[multi],count,0)
            # Absorbed states have no decision. Exclude them from fitting and
            # error statistics, preserving the full tree for policy evaluation.
            alive=np.ones(len(target),bool)
            if t:
                history=Z.reshape(n,4*STEPS,STEPS)[:,:4*t,:t].reshape(-1,t)
                alive=np.max(abs(acc.reshape(-1,t)@history.T),axis=1)<=1
                if reference:assert np.all(target[~alive].min(1)==1)
            # Recompute the most reliable fixed remaining schedule at every history.
            pchoice=[]
            for z0 in (multi if reference else []):
                ids=plan2[z0]
                planrisk=leaf[ids].reshape(len(ids),count,-1).mean(2)
                pchoice.append(P[ids[planrisk.argmin(0)],t]+1)
            options.append((t,multi,inputs,target,np.array(pchoice),alive))
    if not reference:return dict(n=n,leaf=leaf,op=options)
    return dict(n=n,v=float(v[0,0]),leaf=leaf,op=options,open=float(leaf.mean(1).min()))


def rollout(data,kind,policy=None):
    v=data['leaf'].reshape(len(P),2**MOVE,-1).mean(2)
    idx=0
    for t in reversed(range(MOVE)):
        _,child,_,_=TREE[t]
        count=2**t
        out=v.reshape(len(v),count,2).mean(2)
        sel=np.repeat((child>=0).argmax(1)[:,None],count,1)
        if idx<len(data['op']) and data['op'][idx][0]==t:
            _,multi,X,Y,mpc,_=data['op'][idx]
            idx+=1
            if kind=='mpc':sel[multi]=mpc
            elif kind=='oracle':sel[multi]=Y.argmin(1).reshape(-1,count)
            else:
                pred=policy[:len(Y)]
                policy=policy[len(Y):]
                sel[multi]=np.where(Y<=1,pred,3.).argmin(1).reshape(-1,count)
        i=child[np.arange(len(child))[:,None],sel]
        assert i.min()>=0
        v=out[i,np.arange(count)[None,:]]
    return float(v[0,0])


class Scorer(nn.Module):
    def __init__(self,pooled):
        super().__init__()
        self.pooled=pooled
        if pooled:self.enc=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(68 if pooled else 59,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,x):
        if self.pooled:
            cups=x[:,3:].reshape(-1,8,7)
            mask=cups[:,:,6:]
            z=self.enc(cups)
            x=torch.cat([x[:,:3],(z*mask).sum(1),z.masked_fill(mask==0,-1.e5).amax(1),mask.sum(1)/8],1)
        return self.head(x)


def xy(data):
    x,y=[torch.tensor(np.vstack([o[j] for d in data for o in d['op']])) for j in [2,3]]
    return x,y,np.concatenate([o[5] for d in data for o in d['op']])


def train(a,x,y,kind,seed):
    torch.manual_seed(seed)
    net=Scorer(kind=='set')
    assert torch.isfinite(x).all() and x.abs().max()<5 and (y.min(1).values<=1).all()
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    iters=a.train or 2600
    for i in range(iters):
        ids=torch.randint(len(x),(384,))
        z=x[ids]
        if kind=='shuffled':
            cups=z[:,3:].reshape(-1,8,7)
            p=torch.rand(len(z),8).argsort(1)
            z=torch.cat([z[:,:3],cups[torch.arange(len(z))[:,None],p].flatten(1)],1)
        opt.param_groups[0]['lr']=.00015+.00285*.5*(1+np.cos(np.pi*i/iters))
        v=y[ids]
        pred=net(z)
        loss=nn.functional.binary_cross_entropy_with_logits(pred[v<=1],v[v<=1])
        assert torch.isfinite(loss), (i, pred.min(), pred.max())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    assert all(torch.isfinite(p).all() for p in net.parameters())
    np.savez_compressed(a.out/f'{kind}_{seed}.npz',**{k:v.detach().numpy() for k,v in net.state_dict().items()})
    return net.eval()


def run(a):
    tic=time.perf_counter()
    tr=[build(720000+i,[2,4,6][i%3]) for i in range(360)]
    test=[build(a.test+4*i+j,n) for i in range(a.paths) for j,n in enumerate([3,4,5,8])]
    rows=[]
    for i,d in enumerate(test):
        assert d['v']==rollout(d,'oracle')
        mpc=rollout(d,'mpc')
        assert d['v']<=mpc and d['v']<=d['open']
        rows.append(dict(n=d['n'],seed=a.test+i,optimal=d['v'],open=d['open'],mpc=mpc))
    x,y,train_alive=xy(tr)
    z,target,test_alive=xy(test)
    write_json(a.out/'nodes.json',dict(train=len(x),train_alive=int(train_alive.sum()),
                                       test=len(z),test_alive=int(test_alive.sum())))
    x,y=x.numpy()[train_alive],y.numpy()[train_alive]
    x,y=torch.tensor(x),torch.tensor(y)
    result={}
    print('data',len(x),len(z),'s',time.perf_counter()-tic,flush=True)
    for kind in ['set','ordered','shuffled']:
        for seed in (a.seed,227,331):
            t=time.perf_counter()
            net=train(a,x,y,kind,seed)
            with torch.no_grad():
                pred=net(z).sigmoid().numpy()
                swap=z.clone()
                swap[:,3:10]=z[:,10:17]
                swap[:,10:17]=z[:,3:10]
                shuffled=net(swap).sigmoid().numpy()
                delta=float(abs(pred-shuffled).max())
                if kind=='set':assert delta<1.e-4
            nm=f'{kind}_{seed}'
            j=0
            for d,row in zip(test,rows):
                k=sum(len(o[3]) for o in d['op'])
                row[nm]=rollout(d,kind,pred[j:j+k])
                assert row[nm]>=row['optimal']
                j+=k
            assert j==len(pred)
            mask=(target.numpy()<=1.)&test_alive[:,None]
            result[nm]=dict(seconds=time.perf_counter()-t,swap_max=delta,
                mae=float(abs(pred[mask]-target.numpy()[mask]).mean()),
                parameters=sum(w.numel() for w in net.parameters()))
            print(nm,result[nm],flush=True)
            save(a.out/'risks.csv',rows)
            write_json(a.out/'fits.json',result)
    for n in (3,4,5,8):
        g=[r for r in rows if r['n']==n]
        print(n,{k:round(float(np.mean([r[k] for r in g])),4) for k in g[0]},flush=True)
