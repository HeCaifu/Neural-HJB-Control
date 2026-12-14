"""Fourth cell of solver x objective comparison. See theory/beam_equal.md."""
import beam_same as bs
from beam_peak import train, Joint, value, weight_id, COST
from beam_peak_eval import (simulate, verify_replay, inputs, read, record, join, Net, readjson, write_json,
                           metadata, digest, vec, save, summary)
from pathlib import Path
from scipy.special import ndtri
import numpy as np
import torch
import argparse, time, sys
PRIOR=bs.GPU/'20261213_beam_same_v1'
OLD=(14400.,.12,300.)

class Nodes(Joint):
    """Old MPC endpoint objective. Keep even the history inputs identical to the joint solver."""
    def __init__(self,b,p,na,seed,weights):
        assert tuple(weights)==OLD
        super().__init__(b,p,na,seed,weights)
        self.diag=vec(np.array([.5*b.sig**2*(b.weights[k+1]*b.Q.diagonal()+
                  (b.G.diagonal() if k==b.N-1 else 0)) for k in range(b.N)]))

    @torch.no_grad()
    def choose(self,k,x,m,future):
        a=self.actions
        noise,end=self.quad[k]
        ans=[]
        start=0
        for v in x.split(max(16,393216//(len(a)*len(noise)))):
            xu=torch.cat([v[:,None,:].expand(-1,len(a),-1),a[None,:,None].expand(len(v),-1,1)],-1)
            nxt=(xu@self.next)[:,:,None,:]+end
            margins=(xu@self.signal-self.bounds[k])[:,:,None,:]+noise
            d=margins[:,:,:,-4:].relu()
            cost=14400*self.b.weights[k+1]*d.square().sum(-1)+(nxt.square()*self.diag[k]).sum(-1)
            if future is not None:
                h=m[start:start+len(v)].reshape(-1,1,1)
                history=torch.maximum(h,margins.amax(-1))
                cost+=value(future,nxt.reshape(-1,8),history.reshape(-1,1)).reshape_as(cost)
            q=cost.mean(-1)+.009*a.square()
            y,j=q.min(1)
            ans.append(torch.stack((y,a[j]),1))
            start+=len(v)
        return torch.cat(ans)

def check_nodes():
    rng=np.random.default_rng(129)
    worst=0.
    for r,k in [(0,0),(1,6),(2,14)]:
        b=bs.beam(r)
        step=Nodes(b,128,25,bs.QUAD,OLD)
        x=rng.normal(size=(16,8))*.24
        m=np.maximum(0,rng.normal(size=16)*.016)
        q=bs.innovations(k,1,128)
        def tail(z):
            return .1*z[:,0:1]**2+.1*z[:,8:9]+.02
        fut=tail if k+1<b.N else None
        opt=step.choose(k,vec(x),vec(m),fut).cpu().numpy()
        costs=[]
        for u in bs.U:
            y=x[:,None,:]
            h=m[:,None]
            for i in range(8):
                y=y@b.Fs.T+b.Ds*u+q[:,i*8:(i+1)*8]
                gap=np.maximum(y@b.C.T-b.fine[k,4*i:4*i+4],0.)
                h=np.maximum(h,gap.max(2))
            c=.009*u*u+b.weights[k+1]*(.5*np.sum((y@b.Q)*y,axis=-1)+14400*(gap**2).sum(2))
            if fut:
                c+=COST*np.expm1(.1*(y[:,:,0]/b.sig)**2+.1*h/.02+.02)
            else:
                c+=.5*np.sum((y@b.G)*y,axis=-1)
            costs.append(c.mean(1))
        target=np.min(costs,0)
        np.testing.assert_allclose(opt[:,0],target,atol=2e-5,rtol=2e-5)
        np.testing.assert_allclose(opt[:,1],bs.U[np.argmin(costs,0)],atol=2e-6)
        worst=max(worst,float(np.max(abs(opt[:,0]-target)/(1+abs(target)))))
    print('old one-step checks passed',worst,flush=True)
    return worst

def cells(a):
    nn=Net(a.out/weight_id(OLD),step_class=Nodes)
    for key,parts,seed in [('paired',4,927453),('fresh',1,3705411)]:
        folder=a.out/key
        for i in range(parts):
            part=folder/f'part{i}'
            part.mkdir(parents=True)
            src=PRIOR/key/f'part{i}'
            data=inputs(src/'inputs' if key=='fresh' else bs.BASE/f'part{i}',seed+1009*i)
            result=simulate(data,nn)
            record(part,'n0',result)
            verify_replay(data,part,'n0')
            del data
            print('fourth cell verified',key,i,flush=True)
        d=join(PRIOR/key,['mpc_old_score','mpc_joint','joint'])
        sims={'n0':join(folder,['n0'])['n0'],'n1':d['joint'],'m0':d['mpc_old_score'],'m1':d['mpc_joint']}
        rows=[]
        for tag,sim in sims.items():
            np.testing.assert_array_equal(sim['route'],d['joint']['route'])
            rows.append(dict(**summary(tag,sim),joint_loss=bs.measures(sim)['joint_loss'][0]))
            print(tag,rows[-1]['n'],rows[-1]['hits'],rows[-1]['effort'],flush=True)
        save(folder/'results.csv',rows)
        scores={k:bs.measures(v) for k,v in sims.items()}
        stats=[]
        for label,coeff in [('n1-n0',[1,-1,0,0]),('m1-m0',[0,0,1,-1]),('n0-m0',[0,1,0,-1]),
                            ('n1-m1',[1,0,-1,0]),('interaction',[1,-1,-1,1])]:
            for metric in scores['n0']:
                estimates=[scores[t][metric] for t in ('n1','n0','m1','m0')]
                delta=sum(w*t[0] for w,t in zip(coeff,estimates))
                arr=sum(w*t[1] for w,t in zip(coeff,estimates))
                half=ndtri(1-.05/10)*arr.std(ddof=1)/np.sqrt(len(arr))
                stats.append(dict(contrast=label,metric=metric,diff=delta,lo=delta-half,hi=delta+half))
        save(folder/'effects.csv',stats)

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('mode')
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=194)
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--points',type=int,default=12288)
    p.add_argument('--part',type=int,default=0)
    a=p.parse_args(argv)
    a.out.mkdir(exist_ok=False,parents=True)
    torch.set_float32_matmul_precision('highest')
    clock=time.perf_counter()
    meta=metadata()
    meta.update(gpu=torch.cuda.get_device_name(),seed=a.seed,quad=51008,
                test=[927453+1009*i for i in range(4)]+[3705411],calibration=450861)
    for f in [bs.CU,*[bs.CU.with_name(v+'.py') for v in ('compare','three_models','three_beam','lift_hybrid')]]:
        meta['sha256'][f.name]=digest(f)
    write_json(a.out/'meta.json',meta)
    if a.mode=='old':
        meta['score_check']=check_nodes()
        start=time.perf_counter()
        train(a,OLD,step_class=Nodes)
        meta['training_s']=time.perf_counter()-start
        write_json(a.out/'meta.json',meta)
        cells(a)
    else:
        from beam_equal_eval import run
        run(a,meta)
    meta['elapsed_s']=time.perf_counter()-clock
    write_json(a.out/'meta.json',meta)
