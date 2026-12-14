"""Grid-free post-decision value iteration for the landing problem."""
from three_deck import *
from scipy.stats import qmc
from scipy.special import ndtri


class Backup:
    def __init__(self):
        self.net={}

    @torch.no_grad()
    def raw(self,n,x):
        if n==1:return np.ones((len(x),3))
        y=self.net[n](torch.tensor(x,dtype=torch.float32)).sigmoid().numpy()
        y[abs(x[:,0])>3.0]=1.
        if n<=2:y[:,0]=1
        if n<4:y[:,2]=1
        return y

    def at(self,n,x):
        z=np.repeat(x[:,None,:],5,1)
        z[:,:,0]+=DELTA*U
        y=self.raw(n,z.reshape(-1,2)).reshape(-1,5,3)
        return np.column_stack((y[:,:,0],y[:,:,1],touch(x[:,0],x[:,1]),y[:,2,2]))

    def update(self,n,z):
        # Repeated Sobol quadrature for P0. Compute the minimum separately at
        # each future observation. The middle command has u=0.
        ans=[]
        for x in np.array_split(z,12):
            q=self.at(n-1,x.reshape(-1,2))
            p=np.column_stack((q[:,:10].min(1),q[:,10:].min(1),q[:,2]))
            ans.append(p.reshape(len(x),-1,3).mean(1))
        return np.vstack(ans)

    def fit(self,a,seed):
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed+951)
        F,D,S=deck()
        np.testing.assert_allclose(F@np.array([DELTA,0]),D)
        assert U[2]==0
        for n in range(2,BUDGET+1):
            x=rng.uniform([-3,-2.45],[3,2.45],(1536,2))
            x[:896]=rng.uniform(-1.5,1.5,(896,2))
            sob=qmc.Sobol(2,scramble=True,seed=seed+100*n)
            noise=ndtri(sob.random_base2(7).clip(1.e-10,1-1.e-10))@np.linalg.cholesky(S).T
            z=(x@F.T)[:,None,:]+noise
            val=self.update(n,z)
            if n==2:
                np.testing.assert_allclose(val[:,0],1.)
                y=z[:4].reshape(-1,2)
                np.testing.assert_allclose(val[:4,1],touch(*y.T).min(1).reshape(4,-1).mean(1))
            assert ((val>=0)&(val<=1)).all()
            X=torch.tensor(x,dtype=torch.float32)
            Y=torch.tensor(val,dtype=torch.float32)
            net=nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3))
            opt=torch.optim.Adam(net.parameters(),lr=.005)
            iters=a.train or 900
            for i in range(iters):
                opt.param_groups[0]['lr']=.0001+.0049*.5*(1+np.cos(np.pi*i/iters))
                ids=torch.randint(len(X),(256,))
                loss=nn.functional.binary_cross_entropy_with_logits(net(X[ids]),Y[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            self.net[n]=net.eval()
            np.savez_compressed(a.out/f'{seed}_{n}.npz',**{k:w.detach().numpy() for k,w in net.state_dict().items()})


def run(a):
    rows=[]
    stats=[]
    grid=None
    data=noise(a.test,a.paths)
    for seed in [a.seed,227,331]:
        b=Backup()
        mark=time.perf_counter()
        b.fit(a,seed)
        train=time.perf_counter()-mark
        tag=f'fit{seed}'
        raw,outside=simulate(data,b.at)
        np.savez_compressed(a.out/(tag+'.npz'),**raw)
        if grid is None:grid=Grid(.02)
        stat=dict(method=tag,train_seconds=train,**probes(grid,b.at))
        stats.append(stat)
        save(a.out/'probe.csv',stats)
        row=dict(method=tag,**{k:v.mean() for k,v in raw.items()},outside=outside)
        rows.append(row)
        print(row,stat,flush=True)
        save(a.out/'results.csv',rows)
