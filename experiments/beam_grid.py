"""Semi-Lagrangian grid for a sample-and-hold stochastic HJB.

Rotate each mode so F^-1 D is parallel to its second grid axis. Then the
expectation uses one tensor-product operator for all inputs. Only two scalar
translations remain even in 4D. All interpolation uses four adjacent nodes.
"""
import time
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.linalg import block_diag
from beam_stage1 import R, PENALTY


def device_info(device):
    torch.set_float32_matmul_precision('highest')
    return dict(torch=torch.__version__,cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0) if device=='cuda' else device,
                precision='float32, TF32 off', probe_seed=41729)


def basis(position,n):
    """Cubic Lagrange on node positions 0,...,n-1. Constant outside."""
    t = position.clip(0,n-1)
    j = (t.long() if torch.is_tensor(t) else t.astype(np.int32)).clip(1,n-3)
    a = t-j
    weights = (-a*(a-1)*(a-2)/6, (a+1)*(a-1)*(a-2)/2,
               -(a+1)*a*(a-2)/2, (a+1)*a*(a-1)/6)
    if torch.is_tensor(t):
        return j[...,None]+torch.arange(-1,3,device=t.device),torch.stack(weights,-1)
    return j[...,None]+np.arange(-1,3,dtype=np.int32),np.stack(weights,-1)


def pair_index(a,v,n):
    i,p = basis(a,n)
    j,q = basis(v,n)
    return ((i[...,None]*n+j[...,None,:]).reshape(*v.shape,16),
            (p[...,None]*q[...,None,:]).reshape(*v.shape,16))


def expectation(n,radius,F,W,gh):
    """Rows give E[f(F x + noise)], integrated by product Gauss-Hermite."""
    xi,wt = np.polynomial.hermite.hermgauss(gh)
    cloud = np.stack(np.meshgrid(xi,xi,indexing='ij'),-1).reshape(-1,2)
    cloud = np.sqrt(2)*cloud@np.linalg.cholesky(W).T
    prob = np.outer(wt,wt).ravel()/np.pi
    grid = np.linspace(-radius,radius,n)
    mean = np.stack(np.meshgrid(grid,grid,indexing='ij'),-1).reshape(-1,2)@F.T
    from scipy.sparse import vstack
    blocks = []
    for i in range(0,len(mean),2048):
        y = (mean[i:i+2048,None,:]+cloud+radius)*((n-1)/(2*radius))
        ids,weights = pair_index(y[:,:,0],y[:,:,1],n)
        weights *= prob[None,:,None]
        mat = csr_matrix((weights.ravel(),ids.ravel(),np.arange(len(y)+1)*16*gh**2),
                         shape=(len(y),n*n))
        mat.sum_duplicates()
        blocks.append(mat)
    op = vstack(blocks).tocsr()
    assert np.max(np.abs(op.sum(1)-1))<1e-11
    return op


def parabola(values,actions,du):
    """Minimize over actions then interpolate near the best node, incl. endpoints."""
    lowest,idx = values.min(0)
    mid = idx.clip(1,len(actions)-2)
    x,y,z = torch.gather(values,0,torch.stack([mid-1,mid,mid+1]))
    curv = x+z-2*y
    slope = .5*(z-x)
    offset = (-slope/curv.clamp(min=1.e-12)).clip(-1,1)
    estimate = y+offset*(slope+.5*curv*offset)
    take = (estimate<lowest)&(curv>0)
    return (torch.where(take,estimate,lowest),
            torch.where(take,actions[mid]+du*offset,actions[idx]))


class Table:
    def __init__(self,b,n,args):
        self.b,self.n,self.dev = b,n,args.device
        self.radius = args.radius
        self.dx = 2*args.radius/(n-1)
        self.vec = lambda x: torch.as_tensor(x,device=self.dev,dtype=torch.float32)
        rolls = []
        shift = np.linalg.solve(b.F,b.D).reshape(-1,2)
        for (q,v),sd in zip(shift,b.sd):
            rolls.append(np.array([[v,-q],[q,v]])/(sd*np.hypot(q,v)))
        self.T = block_diag(*rolls)
        self.inv = np.linalg.inv(self.T)
        self.delta = self.T@shift.ravel()/self.dx
        assert abs(self.delta[::2]).max()<1.e-10
        F = self.T@b.F@self.inv
        W = self.T@b.W@self.T.T
        self.ops = []
        self.transforms = []
        self.na = args.na
        self.du = 2*b.cap/(args.na-1)
        acts = np.linspace(-b.cap,b.cap,args.na)
        self.a = self.vec(acts)
        for j in range(b.m):
            sl = slice(2*j,2*j+2)
            op = expectation(n,args.radius,F[sl,sl],W[sl,sl],args.gh)
            self.ops.append(self.vec(op.toarray()) if b.m==2 else op.astype(np.float32))
            loc = np.arange(n)[None,:]+self.delta[2*j+1]*acts[:,None]
            ix,ww = basis(loc,n)
            mat = np.zeros((len(acts),n,n))
            np.put_along_axis(mat,ix,ww,axis=2)
            self.transforms.append(self.vec(mat))
        nodes = torch.linspace(-args.radius,args.radius,n,device=self.dev)
        self.x = torch.stack(torch.meshgrid(*([nodes]*b.d),indexing='ij'),-1)@self.vec(self.inv.T)
        self.pen = self.x@self.vec(b.C.T)
        self.quad = .5*(self.x.square()*self.vec(np.diag(b.Q).copy())).sum(-1)
        self.end = .5*(self.x.square()*self.vec(np.diag(b.G).copy())).sum(-1)
        self.post = [None]*b.N
        self.outside = 0

    def integrate(self,V):
        if self.b.d==2:
            return self.vec((self.ops[0]@V.cpu().numpy().ravel()).reshape(self.n,self.n))
        n = self.n
        return (self.ops[0]@V.reshape(n*n,n*n)@self.ops[1].T).reshape([n]*4)

    def minimize(self,W):
        n = self.n
        # v_j -> v_j + beta_j*a. Both modes use the SAME action a.
        if self.b.d==2:
            q = W@self.transforms[0].transpose(1,2)
        else:
            w = W.permute(0,2,1,3).reshape(n**3,n)
            y = w@self.transforms[1].view(-1,n).T
            y = y.reshape(n*n,n,self.na,n).permute(2,0,3,1).reshape(self.na,n**3,n)
            q = torch.bmm(y,self.transforms[0].transpose(1,2))
        q = q.reshape(self.na,-1)
        q += (.5*self.b.h*R*self.a.square())[:,None]
        v,_ = parabola(q,self.a,self.du)
        if self.b.d==2:
            return v.view(n,n)
        return v.view(n,n,n,n).permute(0,3,1,2)

    def value_at(self,V,x,a):
        # Interpolate the post-decision value at the actual state, before minimization.
        n = self.n
        pos = self.vec((x@self.T.T+self.radius)/self.dx)
        idx,wt = [],[]
        for j in range(self.b.m):
            i,w = pair_index(pos[:,2*j,None],pos[:,2*j+1,None]+a[None,:]*self.delta[2*j+1],n)
            idx.append(i)
            wt.append(w)
        if self.b.d==2:
            return (V.flatten()[idx[0]]*wt[0]).sum(-1)
        ids = idx[0][...,None]*(n*n)+idx[1][...,None,:]
        vals = V.flatten()[ids]
        return ((vals*wt[1][...,None,:]).sum(-1)*wt[0]).sum(-1)

    def act(self,k,x):
        seq = []
        self.outside += int((abs(x@self.T.T).max(1)>self.radius).sum())
        for i in range(0,len(x),2048):
            q = self.value_at(self.post[k],x[i:i+2048],self.a)
            _,u = parabola((q+.5*self.b.h*R*self.a.square()).T,self.a,self.du)
            seq.append(u)
        return torch.cat(seq).double().cpu().numpy().clip(-self.b.cap,self.b.cap)

    def backward(self,probe=True):
        b = self.b
        edges = self.vec(b.edges)
        def running(k):
            return b.weights[k]*(self.quad+PENALTY*(self.pen-edges[k]).relu().square().sum(-1))
        V = self.end+running(b.N)
        rng = np.random.default_rng(41729)
        probes = []
        for k in reversed(range(b.N)):
            W = self.integrate(V)
            self.post[k] = W
            V = self.minimize(W)+running(k)
            if probe and k in (0,b.N//4,b.N//2,3*b.N//4):
                state = rng.uniform(-1,1,(128,b.d))*np.repeat(b.sd,2)
                eps = b.sig*.003
                zero = self.a[self.na//2:self.na//2+1]
                vals,up,dn = [self.value_at(V,state+j*eps*b.b,zero).flatten() for j in [0,1,-1]]
                u = self.act(k,state)
                probes.extend(np.column_stack((vals.cpu().numpy(),((up-dn)/(2*eps)).cpu().numpy(),u)).tolist())
        assert torch.isfinite(V).all()
        self.outside = 0
        return float(V[(self.n//2,)*b.d].item()),probes


@torch.inference_mode()
def solve(b,noise,n,args):
    if args.device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    table = Table(b,n,args)
    val,probes = table.backward()
    build = time.perf_counter()-t
    data = b.simulate(noise,table.act)
    extras = dict(V0=val,probes=probes,build_s=build,
                  outside=table.outside,initial_action=float(data['actions'][0,0]),
                  peak_bytes=torch.cuda.max_memory_allocated() if args.device=='cuda' else None)
    return data,extras
