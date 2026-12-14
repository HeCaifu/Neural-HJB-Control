"""Stochastic scan coverage. All monetary/utility weights absent. Units m and s."""
import itertools
import numpy as np
from scipy.special import ndtr
import torch
from torch import nn

D, N, H, SPEED, RATE, WIDTH, PITCH, SD0 = 12, 16, .5, 4., 1., 12., 10.5, .9
STEP = H * RATE
DS = H * SPEED
M = WIDTH - PITCH
ACTIONS = np.array([-STEP, 0., STEP])
TABLE = np.linspace(-24,24,48001)

def gap(x):
    return np.concatenate((x[...,:1],np.diff(x,axis=-1),-x[...,-1:]),axis=-1)

def surrogate(x):
    b=gap(x)-M
    b[...,0]+=M/2
    b[...,-1]+=M/2
    return np.maximum(b,0).sum(-1)

def geometric(x):
    """Exact interval union clipped to [0,d*pitch], equal-width strips."""
    c=np.sort(x+PITCH*(np.arange(x.shape[-1])+.5),axis=-1)
    w=PITCH*x.shape[-1]
    left=np.clip(c-WIDTH/2,0,w)
    right=np.clip(c+WIDTH/2,0,w)
    covered=right-left
    covered[...,1:]=np.maximum(0,right[...,1:]-np.maximum(left[...,1:],right[...,:-1]))
    return np.maximum(0,w-covered.sum(-1))

def plus(a,sd):
    z=a/sd
    return a*ndtr(z)+sd/np.sqrt(2*np.pi)*np.exp(-z*z/2)

def solve(x,shifts,edge,pair,node=None):
    """Min-sum chain. edge [B,2,K], pair [B,d-1,K,K], optional node [B,d,K]."""
    b,d=x.shape
    costs=edge[:,0]
    if node is not None: costs=costs+node[:,0]
    path=[]
    for j in range(d-1):
        work=costs[:,:,None]+pair[:,j]
        path.append(work.argmin(1))
        costs=work.min(1)
        if node is not None: costs+=node[:,j+1]
    costs=costs+edge[:,1]
    ids=np.empty((b,d),dtype=np.int32)
    ids[:,-1]=costs.argmin(-1)
    row=np.arange(b)
    for j in range(d-2,-1,-1):
        ids[:,j]=path[j][row,ids[:,j+1]]
    return costs.min(-1),shifts[ids]

def plan_tables(horizon,sig=1.):
    """Precompute mean one-edge losses for every displacement in open-loop planning."""
    seq=np.array(list(itertools.product(ACTIONS,repeat=horizon)))
    cumulative=np.cumsum(seq,axis=1)
    tabs=[]
    for j in range(horizon):
        sd=sig*np.sqrt(H*(j+1))
        tabs.append((plus(TABLE-M/2,sd),plus(TABLE-M,sd*np.sqrt(2))))
    return seq,cumulative,tabs

def interp(x,y):
    # Linear interpolation on a uniform grid, with a clip counter in the tests.
    z=np.clip((x+24.)*1000.,0.,len(y)-1.000001)
    i=z.astype(np.int32)
    return y[i]+(z-i)*(y[i+1]-y[i])

def mpc(x,config):
    seq,cumulative,tabs=config
    k=seq.shape[0]
    edge=np.zeros((len(x),2,k))
    pair=np.zeros((len(x),x.shape[1]-1,k,k))
    for j,(e,p) in enumerate(tabs):
        a=cumulative[:,j]
        # compute only distinct arguments of the expected hinges
        delta=np.arange(-2*(j+1),2*(j+1)+1)*STEP
        left=interp(x[:,:1]+delta,e)
        right=interp(-x[:,-1:]+delta,e)
        idx=np.rint(a/STEP).astype(int)
        edge[:,0]+=left[:,idx+2*(j+1)]
        edge[:,1]+=right[:,-idx+2*(j+1)]
        f=interp(np.diff(x,axis=1)[:,:,None]+delta,p)
        pair+=f[:,:,idx[None,:]-idx[:,None]+2*(j+1)]
    return solve(x,seq[:,0],edge,pair)[1]

class Net(nn.Module):
    """The same univariate trunk is used for all positions and all junctions."""
    def __init__(self):
        super().__init__()
        self.f=nn.Sequential(nn.Linear(1,32),nn.Softplus(beta=2.),nn.Linear(32,24),
                             nn.Softplus(beta=2.),nn.Linear(24,3))
    def forward(self,z):
        return self.f(z[...,None])

def features(net,x):
    # 0 = internal junction, 1 = outer edge, 2 = even node term
    d=x.shape[1]
    z=torch.cat((x[:,1:]-x[:,:-1],x[:,:1],-x[:,-1:],x,-x),1)
    y=net(z)
    out=y[:,:d-1,0].sum(1)+y[:,d-1:d+1,1].sum(1)+y[:,d+1:,2].sum(1)*.5
    return out

def tables(net=None,sig=1.):
    sd=sig*np.sqrt(H)
    p=plus(TABLE-M,sd*np.sqrt(2))
    e=plus(TABLE-M/2,sd)
    a=np.zeros_like(p)
    if net is not None:
        with torch.no_grad():
            vals=net(torch.tensor(TABLE,dtype=torch.float64)).numpy()
        p+=vals[:,0]
        e+=vals[:,1]
        a+=(vals[:,2]+vals[::-1,2])*.5
    return (p,e,a,*(np.gradient(t,.001) for t in (p,e,a)))

def choose(x,tab):
    p,e,a=tab[:3]
    shifts=ACTIONS
    z=x[:,:,None]+shifts
    edge=interp(np.stack((z[:,0],-z[:,-1]),1),e)
    pair=interp(z[:,1:,None,:]-z[:,:-1,:,None],p)
    return solve(x,shifts,edge,pair,interp(z,a))

def valgrad(x,tab):
    p,e,a,dp,de,da=tab
    t=np.diff(x,axis=1)
    bd=np.stack((x[:,0],-x[:,-1]),1)
    v=interp(t,p).sum(1)+interp(bd,e).sum(1)+interp(x,a).sum(1)
    g=interp(x,da)
    r=interp(t,dp)
    g[:,:-1]-=r
    g[:,1:]+=r
    g[:,0]+=interp(x[:,0],de)
    g[:,-1]-=interp(-x[:,-1],de)
    return v,g

def targets(z,prev,rng,mc):
    # Train the continuation part only. Trajectory derivative uses the minimizing action.
    n,d=z.shape
    eps=rng.normal(0,np.sqrt(H),size=(mc//2,n,d))
    x=(z+np.concatenate((eps,-eps),axis=0)).reshape(-1,d)
    values,action=choose(x,prev)
    grad=valgrad(x+action,prev)[1]
    return values.reshape(mc,n).mean(0),grad.reshape(mc,n,d).mean(0)

def train(seed,d,n):
    import time
    start=time.perf_counter()
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=Net().double()
    tabs=[None,tables()]
    weights={}
    history=[]
    for k in range(2,n+1):
        z=rng.normal(size=(4096,d))*rng.uniform(.35,1.55,(4096,1))
        y,g=targets(z,tabs[-1],rng,8)
        t=torch.tensor(z,requires_grad=True)
        v,grad=torch.tensor(y),torch.tensor(g)
        net.float()
        t=t.detach().float().requires_grad_()
        v,grad=v.float(),grad.float()
        opt=torch.optim.Adam(net.parameters(),lr=.005 if k==2 else .002)
        steps=360 if k==2 else 140
        for j in range(steps):
            if j==steps*3//4: opt.param_groups[0]["lr"]*=.2
            idx=torch.randint(len(t),(192,))
            batch=t[idx].detach().requires_grad_()
            val=features(net,batch)
            deriv=torch.autograd.grad(val.sum(),batch,create_graph=True)[0]
            mse=(val-v[idx]).square().mean()
            dmse=(deriv-grad[idx]).square().mean()
            loss=mse/d+dmse
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.double()
        tabs.append(tables(net))
        history.append([k,float(mse.detach()),float(dmse.detach())])
        for key,val in net.state_dict().items(): weights[str(k)+'_'+key]=val.numpy().copy()
    return weights,history,time.perf_counter()-start

def load(path,n,sig=1.):
    net=Net().double()
    out=[None,tables(sig=sig)]
    with np.load(path) as weights:
        for k in range(2,n+1):
            net.load_state_dict({key:torch.tensor(weights[str(k)+'_'+key]) for key in net.state_dict()})
            out.append(tables(net,sig))
    return out
