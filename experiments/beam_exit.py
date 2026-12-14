"""Fitted survival Bellman recursion for the four-state beam, 8 checks per hold."""
from beam_stage1 import Beam, limits, write_json, summary
from beam_stage2 import metadata, N
import hashlib
import numpy as np
import torch
from torch import nn
from pathlib import Path
from scipy.stats import qmc
from scipy.special import ndtri
from time import perf_counter
import argparse


def model(width,d):
    return nn.Sequential(nn.Linear(d,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1)).cuda()


def vec(x):
    return torch.as_tensor(np.asarray(x),device='cuda',dtype=torch.float32)


class Steps:
    def __init__(self,b,paths,actions,seed):
        self.b=b
        self.actions=vec(np.linspace(-b.cap,b.cap,actions))
        A,D=np.eye(b.d),np.zeros(b.d)
        signal=[]
        for j in range(b.sub):
            A,D=b.Fs@A,b.Fs@D+b.Ds
            signal.append(b.C@np.column_stack((A,D)))
        self.signal=vec(np.vstack(signal).T)
        self.next=vec(np.column_stack((b.F,b.D)).T/b.sig)
        self.bounds=vec([np.hstack([limits((k+(j+1)/b.sub)*b.h) for j in range(b.sub)]) for k in range(N)])
        # Separate randomized cubatures for each control interval and for testing.
        self.quad=[]
        for k in range(N):
            sob=qmc.Sobol(b.sub*b.d,scramble=True,seed=seed+103*k)
            z=ndtri(sob.random_base2(int(np.log2(paths))).clip(1e-12,1-1e-12))
            assert len(z)==paths
            w=np.zeros((paths,b.d))
            dis=[]
            for dz in z.reshape(paths,b.sub,b.d).transpose(1,0,2):
                w=w@b.Fs.T+dz@b.Ls.T
                dis.append(w@b.C.T)
            self.quad.append((vec(np.hstack(dis)),vec(w/b.sig)))

    @torch.no_grad()
    def policy(self,k,x,future,price=None):
        # Minimize failure probability. A crossing kills this path immediately.
        a=self.actions
        obs,end=self.quad[k]
        output=[]
        offset=0
        for v in x.split(max(32,524288//(len(a)*len(obs)))):
            xu=torch.cat((v[:,None,:].expand(-1,len(a),-1),a[None,:,None].expand(len(v),-1,1)),2).reshape(-1,self.b.d+1)
            slack=self.bounds[k]-xu@self.signal
            fail=(obs[None,:,:]>slack[:,None,:]).any(2)
            if future is None:
                q=fail.float().mean(1)
            else:
                nxt=(xu@self.next)[:,None,:]+end[None,:,:]
                prob=torch.sigmoid(future(nxt.reshape(-1,self.b.d))).reshape(fail.shape)
                q=prob.masked_fill(fail,1.).mean(1)
            q=q.reshape(-1,len(a))
            # Exact ties in the empirical rule are broken by smaller absolute input.
            rank=q if price is None else q+price[offset:offset+len(v),None]*a.square()
            offset+=len(v)
            idx=torch.where(rank==rank.amin(1,keepdim=True),a.abs()[None,:],torch.inf).argmin(1)
            output.append(torch.stack((q.gather(1,idx[:,None]).flatten(),a[idx]),1))
        return torch.cat(output)


def samples(b,n,seed):
    rng=np.random.default_rng(seed)
    x=np.zeros((n,b.d))
    L=np.linalg.cholesky(b.W)
    bank=[]
    for k in range(N):
        bank.append(x.copy())
        u=np.clip(-x@b.K[k]+rng.normal(0,.25,n),-b.cap,b.cap)
        x=x@b.F.T+u[:,None]*b.D+rng.standard_normal((n,b.d))@L.T
    for k in range(1,N):
        x=bank[k]
        # Include dispersed states but never regress across the absorbing boundary.
        x[n//2:]=rng.normal(size=x[n//2:].shape)*b.sig*.70
        if hasattr(b,'sample_scale'):
            x[n//2:]*=b.sample_scale
        scale=np.maximum((x@b.C.T/b.edges[k]).max(1),1e-8)
        out=scale>=1
        x[out]*=(rng.uniform(.68,.998,out.sum())/scale[out])[:,None]
        assert (x@b.C.T<=b.edges[k]+1e-9).all()
    return bank


def fit(b,args,seed,folder):
    torch.manual_seed(seed)
    tic=perf_counter()
    net=[None]*(N+1)
    bank=samples(b,args.points,seed+27000)
    step=Steps(b,args.quad,args.actions,seed+16000)
    stats=[]
    weights={}
    for k in reversed(range(1,N)):
        x=vec(bank[k])
        y=step.policy(k,x,net[k+1])[:,0]
        x=x/b.sig
        f=model(args.width,b.d)
        opt=torch.optim.Adam(f.parameters(),lr=.006,fused=True)
        for i in range(args.iterations):
            opt.param_groups[0]['lr']=.00025+.00575*.5*(1+np.cos(np.pi*i/args.iterations))
            idx=torch.randint(len(x),(1024,),device='cuda')
            loss=nn.functional.binary_cross_entropy_with_logits(f(x[idx])[:,0],y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net[k]=f.eval()
        with torch.no_grad():
            err=(f(x)[:,0].sigmoid()-y).square().mean().sqrt().item()
        assert np.isfinite(err)
        stats.append(dict(k=k,rmse_train=err,elapsed=perf_counter()-tic))
        for name,param in f.state_dict().items():
            weights[f'{k}_{name}']=param.cpu().numpy()
        if k%4==0:
            print('fit',seed,k,round(err,5),round(perf_counter()-tic,1),flush=True)
    np.savez_compressed(folder/f'net_{seed}.npz',**weights)
    return net,stats


def load_net(path,width,d):
    net=[None]*(N+1)
    with np.load(path) as f:
        for k in range(1,N):
            m=model(width,d)
            m.load_state_dict({s:vec(f[f'{k}_{s}']) for s in m.state_dict()})
            net[k]=m.eval()
    return net


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--nets',type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=[113,227,331])
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--quad',type=int,default=64)
    p.add_argument('--actions',type=int,default=17)
    p.add_argument('--evalquad',type=int,default=128)
    p.add_argument('--evalactions',type=int,default=25)
    p.add_argument('--evalrule',type=int,default=598123)
    p.add_argument('--paths',type=int,default=4096)
    p.add_argument('--test',type=int,default=964703)
    p.add_argument('--dim',type=int,default=4)
    p.add_argument('--plant',type=int,default=4)
    p.add_argument('--points',type=int,default=12288)
    p.add_argument('--iterations',type=int,default=850)
    args=p.parse_args(argv)
    torch.set_float32_matmul_precision('highest')
    from beam_modes import ModalBeam
    assert args.plant>=args.dim
    b=Beam(4,.36,1.10,N,8) if args.dim==4 else ModalBeam(args.dim)
    plant=b if args.plant==args.dim else ModalBeam(args.plant)
    noise=plant.noise(args.paths,args.test)
    folder=args.out
    folder.mkdir(exist_ok=False,parents=True)
    meta=dict(**metadata(),device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
              settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              hash=hashlib.sha256(noise.tobytes()).hexdigest(),runs={})
    write_json(folder/'run.json',meta)
    ev=Steps(b,args.evalquad,args.evalactions,args.evalrule)
    for seed in args.seeds:
        if args.nets:
            net=load_net(args.nets/f'net_{seed}.npz',args.width,b.d)
            stats=[]
        else:
            net,stats=fit(b,args,seed,folder)
        pred=[]
        def ctrl(k,x):
            ans=ev.policy(k,vec(x[:,:b.d]),net[k+1]).cpu().numpy()
            pred.append(ans[:,0])
            return ans[:,1].astype(float).clip(-b.cap,b.cap)
        tic=perf_counter()
        raw=plant.simulate(noise,ctrl)
        elapsed=perf_counter()-tic
        np.savez_compressed(folder/f'roll_{seed}.npz',**{k:v for k,v in raw.items() if k!='states'},pred=pred)
        record=dict(**summary(raw),q0=float(pred[0][0]),u0=float(raw['actions'][0,0]),
                    time_s=elapsed,fit=stats)
        meta['runs'][str(seed)]=record
        write_json(folder/'run.json',meta)
        print('eval',seed,record['hit'],record['q0'],record['effort'],elapsed,flush=True)
