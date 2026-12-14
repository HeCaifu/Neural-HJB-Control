"""Pathwise training on the 8D model. Neural policy outputs actions, never a continuation value."""
from beam_four import *
from beam_exit import Steps
from torch import nn
from scipy.special import expit

def fit(r,start):
    b=bs.beam(r)
    torch.manual_seed(63539+23*r)
    N,B,G,H=b.N,768,len(COEFS),48
    xa=vec(start)
    step=Steps(b,8,25,51008)
    edge=vec(b.fine)
    K,a=bs.regulator(b,150,.5)
    K,a=vec(K),vec(a)
    # Collapse each group of eight substeps to 32 measurements and one state.
    response=np.zeros((64,8))
    out=[]
    for j in range(8):
        response=response@b.Fs.T
        response[8*j:8*(j+1)]+=b.Ls.T
        out.append(response@b.C.T)
    noise_map=vec(np.column_stack([*out,response]))
    first=vec([c[0] for c in COEFS])[:,None]
    rho=vec([c[2] for c in COEFS])[:,None]
    def par(d,h,scale=1.):
        return nn.Parameter(torch.randn(N,1,d,h,device='cuda').expand(-1,G,-1,-1).clone()*scale/d**.5)
    def bias(d):
        return nn.Parameter(torch.zeros(N,G,1,d,device='cuda'))
    params=[par(10,H,1.3),bias(H),par(H,H,1.3),bias(H),par(H,1,.04),bias(1)]
    lr=torch.tensor(.003,device='cuda')
    tau=torch.tensor(.003,device='cuda')
    opt=torch.optim.Adam(params,lr=lr,capturable=True,fused=True)
    silu=torch.nn.functional.silu
    def update():
        opt.zero_grad(set_to_none=True)
        z=xa[torch.randint(len(xa),(B,),device='cuda')].expand(G,B,8)
        w=torch.randn(N,B,64,device='cuda')@noise_map
        m=z[:,:,0]*0.-1.
        Kcost=0.
        for k in range(N):
            x=torch.cat((z/b.sig,(m.relu()/.02).unsqueeze(-1),(m>0).float().unsqueeze(-1)),2)
            h=silu(x@params[0][k]+params[1][k])
            h=silu(h@params[2][k]+params[3][k])
            offset=(h@params[4][k]+params[5][k]).squeeze(-1)
            u=(a[k]-(z*K[k]).sum(-1)+offset).clamp(-1.1,1.1)
            u=u+(bs.project(u)-u).detach()
            Kcost=Kcost+.009*u.square()
            xu=torch.cat([z,u.unsqueeze(-1)],2)
            margin=xu@step.signal+(w[k,:,:32]-edge[k])
            m=torch.maximum(m,margin.amax(2))
            z=xu@step.next*b.sig+w[k,:,32:]
        # Differentiate a smoothed first hit and the path maximum, keeping actual forward actions.
        d=m.relu()/.02
        per=first*torch.sigmoid(m/tau)+d+.25*d.square()+rho*Kcost
        obj=per.mean(1)
        obj.sum().backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        return obj.detach()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    tic=time.perf_counter()
    with torch.cuda.stream(stream):
        for _ in range(8):update()
        use_graph=True
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            loss=update()
        log=[]
        for it in range(1200):
            lr.fill_(.00012+.00288*.5*(1+np.cos(np.pi*it/1200)))
            tau.fill_(.0009+.0021*(1-it/1200))
            graph.replay()
            if it in [0,299,599,899,1199]:
                log.append(dict(iteration=it+1,loss=loss.cpu().tolist()))
        out={f'w{i}':p.detach().cpu().numpy() for i,p in enumerate(params)}
    assert all(np.isfinite(v).all() for v in out.values())
    print('policy route',r,'seconds',round(time.perf_counter()-tic,2),flush=True)
    return out,log

class Direct:
    def __init__(self,root,i):
        self.layers=[]
        for r in range(3):
            p=read(root/'policy'/f'r{r}.npz')
            w=[p[f'w{j}'][:,i].astype(float) for j in range(6)]
            self.layers.append((*w,*bs.regulator(bs.beam(r),150,.5)))
    def action(self,r,k,x,m):
        W,t,L,d,M,e,K,a=self.layers[r]
        z=x[:,:8]
        v=np.column_stack([z/.36,m/.02,m>0])
        h=v@W[k]+t[k]
        h=(h*expit(h))@L[k]+d[k]
        y=((h*expit(h))@M[k]+e[k]).ravel()+a[k]-z@K[k]
        return np.clip(np.rint(y*(12/1.1)),-12,12)*(1.1/12)

def train(a):
    # Random approach states, from a different batch than either selection or testing.
    states=read(bs.CAL/'start.npz')
    rids=states['M'].argmin(1)
    cfg=dict(training_pool=450861,seed=[63539+23*r for r in range(3)],
        adam_steps=1208,batch=768,width=48,starts=[],epochs=[])
    for r in range(3):
        z=states['x'][rids==r,:8]
        assert len(z)>0
        cfg['starts'].append(len(z))
        out,log=fit(r,z)
        record(a.out,f'r{r}',out)
        cfg['epochs'].append(log)
        write_json(a.out/'training.json',cfg)
        torch.cuda.empty_cache()
    p=Direct(a.root,1)
    for r in range(3):
        ctrl=p.action(r,1,states['x'][:30],np.zeros(30))
        W,t,L,d,M,e,K,off=[vec(q[1]) for q in p.layers[r]]
        x=vec(states['x'][:30,:8])
        h=torch.cat((x/.36,torch.zeros(30,2,device='cuda')),1)
        y=nn.functional.silu(nn.functional.silu(h@W+t)@L+d)
        u=bs.project((y@M+e).ravel()+off-x@K)
        np.testing.assert_allclose(ctrl,u.cpu().numpy(),atol=2e-6)
