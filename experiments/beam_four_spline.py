"""Fixed-direction truncated quadratic splines, linear ridge fit of the log continuation."""
from beam_four import *

def design(b,k):
    # No fitted directions or knots. Forecast each signed gap along a fixed linear regulator.
    K,u=bs.regulator(b,150,.5)
    A,d=np.eye(8)*b.sig,np.zeros(8)
    cov=np.zeros((8,8))
    basis=[]
    for l in range(k,min(b.N,k+7)):
        G=b.F-np.outer(b.D,K[l])
        A,d=G@A,G@d+b.D*u[l]
        cov=G@cov@G.T+b.W
        deviation=np.sqrt((b.C@cov@b.C.T).diagonal())
        for j in range(4):
            v=b.C[j]@A
            t=b.C[j]@d-b.edges[l+1,j]
            # Knots at the nominal gap and near the high-probability boundary layer.
            for z,peak,after in [(0.,1.,0.),(1.6,1.,0.),(2.8,0.,-1.)]:
                row=np.r_[v,-peak*.02,after*.08,t+z*deviation[j]]
                basis.append(row/max(.02,np.linalg.norm(v)))
    # Include the first delay before u can have a strong effect, plus saturation hinges.
    T=b.Fs@b.Fs
    for j in range(4):
        v=b.C[j]@T*b.sig
        for h in [0.,.04]:
            basis.append(np.r_[v,-.02,0.,h-b.fine[k,4+j]]/np.linalg.norm(v))
    for sign in [-1,1]:
        v=sign*b.sig*K[k]
        for cap in [0.,.65,1.1]:
            basis.append(np.r_[v,0.,0.,-sign*u[k]-cap]/np.linalg.norm(v))
    # Opposite shifts represent all coordinate linear terms on the fitted domain.
    for j in range(10):
        e=np.eye(10)[j]
        basis.extend([np.r_[e,2.],np.r_[-e,2.]])
    return np.array(basis)

class Spline:
    def __init__(self,W,coef):
        self.W=vec(W[:,:10].T.copy())
        self.t=vec(W[:,10].copy())
        self.c=vec(coef[:-1,None].copy())
        self.bias=float(coef[-1])
    def __call__(self,x):
        h=torch.addmm(self.t,x,self.W)
        return (h.relu_().square_()@self.c).add_(self.bias).clamp_(0.,9.)

def fit(Z,t,W):
    B=np.maximum(Z@W[:,:10].T+W[:,10],0.)**2
    sd=np.sqrt(np.mean(B**2,axis=0)).clip(.05)
    B=np.column_stack([B/sd,np.ones(len(B))])
    ridge=np.eye(B.shape[1])*len(B)*2.e-5
    ridge[-1,-1]=0.
    q=np.linalg.solve(B.T@B+ridge,B.T@t)
    return q/np.r_[sd,1.],np.sqrt(np.mean((B@q-t)**2))

class Interpolant:
    def __init__(self,root,i,folder='spline'):
        self.layers,self.step=[],[]
        for j in range(3):
            b=bs.beam(j)
            p=read(root/folder/f'c{i}_r{j}.npz')
            self.layers.append([None]+[Spline(p[f'W{k}'],p[f'c{k}']) for k in range(1,b.N)]+[None])
            self.step.append(Fast(b,128,25,bs.QUAD,COEFS[i]))
    action=Net.action

@torch.no_grad()
def train(a):
    stats=[]
    for i in a.ids:
        for j in range(3):
            tic=time.perf_counter()
            b=bs.beam(j)
            seed=SEED+23*j+104
            states=list(bank(b,12288,seed))
            step=Fast(b,64,17,seed+2300,COEFS[i])
            future=None
            p={}
            for k in reversed(range(1,b.N)):
                z,m=map(vec,states[k])
                y=step.choose(k,z,m,future)[:,0]
                x=channel(z/b.sig,m[:,None])
                t=torch.log1p(y/COST)
                W=refine(b,k) if a.tag=='dense' else design(b,k)
                c,rmse=fit(x.cpu().numpy().astype(float),t.cpu().numpy().astype(float),W)
                future=Spline(W,c)
                p[f'W{k}'],p[f'c{k}']=W,c
                assert np.isfinite(c).all()
                xx=x[:30].cpu().numpy().astype(float)
                q=(np.maximum(xx@W[:,:10].T+W[:,10],0.)**2@c[:-1]+c[-1]).clip(0.,9.)
                err=np.max(abs(q-future(x[:30]).flatten().cpu().numpy()))
                assert err<.0005
                stats.append(dict(i=i,route=j,k=k,spline_count=len(c)-1,rmse_log=rmse,check=err))
            record(a.out,f'c{i}_r{j}',p)
            save(a.out/'fit.csv',stats)
            print('spline',i,j,round(time.perf_counter()-tic,1),flush=True)

@lru_cache(None)
def compiler():
    from unittest.mock import patch
    with patch.object(bs,'CU',Path(__file__).with_name('beam_four.cu')):
        return bs.Kernel()

class Fast(Joint):
    # Evaluate the same fixed regression with the Gaussian offsets pre-projected.
    checked=set()
    @torch.no_grad()
    def choose(self,k,x,m,future):
        import ctypes as ct
        if future is None:return super().choose(k,x,m,future)
        fn=compiler()
        if not hasattr(future,'parts'):
            obs,end=self.quad[k]
            future.parts=(obs.T.contiguous(),(end@future.W[:8]).T.contiguous(),
                    future.W[8].contiguous(),future.W[9].contiguous(),
                    future.c.contiguous(),(self.next@future.W[:8]).contiguous())
        dw,noise,cm,ch,coef,project=future.parts
        a=self.actions
        n,na,width,paths=len(x),len(a),coef.numel(),dw.shape[1]
        assert paths in (64,128)
        xu=torch.cat([x[:,None,:].expand(-1,na,-1),a[None,:,None].expand(n,-1,-1)],-1).view(-1,9)
        slack=xu@self.signal-self.bounds[k]
        mx=torch.addmm(future.t,xu,project)
        ans=x.new_empty(n,na)
        tensors=[slack,dw,m.contiguous(),mx,noise,cm,ch,coef,ans]
        assert all(t.is_cuda and t.dtype==torch.float32 and t.is_contiguous() for t in tensors)
        args=[ct.c_void_p(t.data_ptr()) for t in tensors]+[ct.c_int(j) for j in (na,width,paths)]
        args.extend([ct.c_float(self.a),ct.c_float(future.bias)])
        par=(ct.c_void_p*len(args))(*[ct.addressof(v) for v in args])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        bs.checked(fn.driver.cuLaunchKernel(fn.fn,n*na,1,1,paths,1,1,0,stream,par,None))
        val,j=(ans+(.009*self.rho)*a.square()).min(1)
        if (paths,width) not in Fast.checked:
            base=super().choose(k,x[:16],m[:16],future)
            torch.testing.assert_close(val[:16],base[:,0],rtol=2e-4,atol=2.e-5)
            Fast.checked.add((paths,width))
        return torch.stack([val,a[j]],1)



def refine(b,k):
    # Additional fixed breakpoints. The box support function is the largest possible
    # correction at one cross section over the remaining held inputs.
    A=np.eye(8)*b.sig
    cov=np.zeros((8,8))
    span=np.zeros((8,0))
    terms=list(design(b,k))
    for l in range(k,min(k+5,b.N)):
        span=np.column_stack([b.F@span,b.D])
        A=b.F@A
        cov=b.F@cov@b.F.T+b.W
        std=np.sqrt((b.C@cov@b.C.T).diagonal())
        braking=b.cap*np.abs(b.C@span).sum(1)
        for j in range(4):
            v=b.C[j]@A
            t=-b.edges[l+1,j]-braking[j]
            norm=np.linalg.norm(v)
            for z in [-1.,.5,1.7,2.8,4.]:
                row=np.r_[v,-.02,0.,t+z*std[j]]/norm
                terms.append(row)
                row2=row.copy()
                row2[9]=-4.
                terms.append(row2)
            for s in [-.6,.1,.8]:
                terms.append(np.r_[v/norm,0.,0.,-s])
    return np.array(terms)
