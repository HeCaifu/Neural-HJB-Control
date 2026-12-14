"""Compare peak HJB with a full-horizon stochastic feedback MPC. See results/beam_same.md."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from beam_peak_eval import (Net, inputs, simulate, read, record, readjson, route, verify_replay,
                            summary, metadata, save, write_json, digest, vec, join)
import argparse, ctypes as ct, time, hashlib, sys
from pathlib import Path
from functools import lru_cache
import torch
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri

BASE=Path('results/windows_ryzen7h260_cpu/20261213_beam_peak_v1/holdout')
GPU=Path('results/windows_rtx5060laptop_cuda128')
CONF=GPU/'20261213_beam_peak_v1/confirm'
CAL=GPU/'20261213_three_v1/confirm_price'
WEIGHTS=CONF.parent/'area194/1_0.25_0.4_0'
CU=Path(__file__).with_suffix('.cu')
QUAD=51008
U=np.linspace(-1.1,1.1,25)

def checked(code):
    if code:raise RuntimeError('CUDA/NVRTC error %d'%code)

class Kernel:
    """Use the local CUDA runtime compiler shipped with PyTorch. No compiler install."""
    def __init__(self):
        torch.cuda.init()
        torch.empty(1,device='cuda')
        self.driver=ct.WinDLL('nvcuda.dll')
        lib=Path(torch.__file__).parent/'lib'
        self.rt=rt=ct.CDLL(str(next(p for p in lib.glob('nvrtc64_*.dll') if '.alt.' not in p.name)))
        prog=ct.c_void_p()
        checked(rt.nvrtcCreateProgram(ct.byref(prog),CU.read_bytes(),b'score.cu',0,None,None))
        arch=''.join(map(str,torch.cuda.get_device_capability()))
        opts=(ct.c_char_p*1)(('--gpu-architecture=compute_'+arch).encode())
        code=rt.nvrtcCompileProgram(prog,1,opts)
        n=ct.c_size_t()
        if code:
            checked(rt.nvrtcGetProgramLogSize(prog,ct.byref(n)))
            log=ct.create_string_buffer(n.value)
            checked(rt.nvrtcGetProgramLog(prog,log))
            raise RuntimeError(log.value.decode())
        checked(rt.nvrtcGetPTXSize(prog,ct.byref(n)))
        ptx=ct.create_string_buffer(n.value)
        checked(rt.nvrtcGetPTX(prog,ptx))
        checked(rt.nvrtcDestroyProgram(ct.byref(prog)))
        self.module=ct.c_void_p()
        self.fn=ct.c_void_p()
        checked(self.driver.cuModuleLoadData(ct.byref(self.module),ptx))
        checked(self.driver.cuModuleGetFunction(ct.byref(self.fn),self.module,b'score'))

    def __call__(self,x,m,v,q,noise,old):
        b,j,h=v.shape
        paths=noise.shape[-1]
        assert noise.shape==(h*64,paths) and paths%128==0 and q.numel()==40+40*h
        assert x.shape==(b,8) and m.numel()==b
        loss=x.new_empty((b,j,paths//128))
        tensors=(x,m,v,q,noise,loss)
        assert all(a.is_contiguous() and a.is_cuda and a.dtype==torch.float32 for a in tensors)
        args=[ct.c_void_p(a.data_ptr()) for a in tensors]+[ct.c_int(i) for i in (j,h,paths,old)]
        params=(ct.c_void_p*len(args))(*[ct.addressof(a) for a in args])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        checked(self.driver.cuLaunchKernel(self.fn,b*j,paths//128,1,128,1,1,0,stream,params,None))
        return loss.mean(-1)

@lru_cache(None)
def beam(r):
    return route(8,r)

def regulator(b,scale,center):
    # Reference feedback for a shooting plan. This only initializes the search.
    # The tracking target is a fraction of the midpoint of the feasible interval.
    P=b.G.copy()
    p=np.zeros(8)
    gains=[]
    for k in reversed(range(b.N)):
        edge=b.edges[k+1]
        pos=b.C[:2]
        w=scale*np.exp(-(np.minimum(edge[:2],edge[2:])-.06)/.035)
        Q=b.Q+pos.T@(w[:,None]*pos)
        ref=center*(edge[:2]-edge[2:])/2
        P=P+b.weights[k+1]*Q
        p=p-b.weights[k+1]*pos.T@(w*ref)
        den=.15*.12+b.D@P@b.D
        K=b.D@P@b.F/den
        a=-b.D@p/den
        gains.insert(0,(K,a))
        p=b.F.T@(p+P@b.D*a)
        P=b.F.T@P@(b.F-np.outer(b.D,K))
    return np.stack([k for k,a in gains]),np.array([a for k,a in gains])

@lru_cache(None)
def innovations(k,h,s):
    # The first 128 forecasts at a node are identical to the neural quadrature.
    # Subsequent stages use independent scrambles and independent row permutations.
    b=beam(0)
    rng=np.random.default_rng(92814+831*k)
    out=[]
    for i in range(h):
        seed=QUAD+103*k if i==0 else 628420+731*k+i
        z=ndtri(qmc.Sobol(64,scramble=True,seed=seed).random_base2(int(np.log2(s))).clip(1e-12,1-1e-12))
        if i:z=z[rng.permutation(s)]
        out.append((z.reshape(s,8,8)@b.Ls.T).reshape(s,64))
    return np.hstack(out)

def pack(b,k,K):
    return vec(np.concatenate([np.stack([b.Fs[i:i+2,i:i+2] for i in range(0,8,2)]).ravel(),
                         b.Ds,b.C[:2].ravel(),K[k:].ravel(),b.fine[k:].ravel()]))

def project(y):
    return (y*(12/1.1)).round().clamp(-12,12)*(1.1/12)

class Shooting:
    """Optimize the first move and a sequence of saturated affine feedback offsets."""
    def __init__(self,kernel,scale,center,iters,s,old=False):
        self.kernel,self.iters,self.old=kernel,iters,old
        self.actions=vec(U)
        self.banks={}
        for r in range(3):
            b=beam(r)
            K,a=regulator(b,scale,center)
            for k in range(b.N):
                h=b.N-k
                q=pack(b,k,K)
                noise=vec(innovations(k,h,s).T.copy())
                z=ndtri(qmc.Sobol(h,scramble=True,seed=623377+37*k+17*r).random_base2(8).clip(1e-9,1-1e-9))
                self.banks[r,k]=q,noise,vec(a[k:]),vec(z)
    @torch.no_grad()
    def decide(self,r,k,x,m):
        par,w,a,eps=self.banks[r,k]
        n=len(x)
        h=len(a)
        def scan(tail):
            v=tail[:,None,:].expand(n,25,h).clone()
            v[:,:,0]=self.actions
            return v,self.kernel(x,m,v,par,w,self.old)
        if h==1 or self.iters==0:
            v,c=scan(a.expand(n,h))
            return self.actions[c.argmin(1)]
        v,c=scan(a.expand(n,h))
        # Top 8 complete plans are carried forward, with 32 new plans per update.
        # The first pass scans all feasible current actions. The last pass repeats
        # that scan for the best tail. At no time is a realized future noise read.
        sd=torch.full_like(x[:,:1],.5).expand(n,h).clone()
        sd[:,0]=.34
        for it in range(self.iters):
            scores,idx=c.topk(8,largest=False)
            elite=v.gather(1,idx[:,:,None].expand(-1,-1,h))
            mean=elite.mean(1)
            if it:sd=(.2*sd+.8*elite.std(1)).clamp_min(.065)
            fresh=mean[:,None,:]+sd[:,None,:]*eps[None,it*32:it*32+32]
            fresh[:,:,0]=project(fresh[:,:,0])
            cand=self.kernel(x,m,fresh,par,w,self.old)
            c=torch.cat([scores,cand],1)
            v=torch.cat([elite,fresh],1)
        tail=v.gather(1,c.argmin(1)[:,None,None].expand(-1,1,h)).squeeze(1)
        v,c=scan(tail)
        return self.actions[c.argmin(1)]
    def action(self,r,k,x,m):
        return self.decide(r,k,vec(x[:,:8].copy()),vec(m)).cpu().numpy()

def check(kernel):
    rng=np.random.default_rng(965236)
    worst=0
    for r,k,s in [(0,0,128),(1,4,256),(2,14,128)]:
        b=beam(r)
        h=b.N-k
        K,a=regulator(b,1200,.6)
        noise=innovations(k,h,s)
        plan=a[k:]+rng.normal(0,.34,(4,6,h))
        plan[:,:,0]=rng.choice(U,(4,6))
        mem=np.array([0.,0.,.017,.043])
        x=rng.normal(0.,.28,(4,8))
        for old in [False,True]:
            q=kernel(vec(x),vec(mem),vec(plan),pack(b,k,K),vec(noise.T.copy()),old).cpu().numpy()
            y=x[:,None,None,:]
            peak=mem[:,None,None]
            c=0.
            for l in range(h):
                u=plan[:,:,l,None]
                if l:
                    u=np.round((u-y@K[k+l])*12/1.1).clip(-12,12)*(1.1/12)
                c=c+(.009 if old else .0036)*u*u
                for j in range(8):
                    y=y@b.Fs.T+u[...,None]*b.Ds+noise[:,64*l+8*j:64*l+8*j+8]
                    d=(y@b.C.T-b.fine[k+l,4*j:4*j+4]).clip(min=0)
                    peak=np.maximum(peak,d.max(-1))
                if old:
                    c=c+b.weights[k+l+1]*(.5*(y*y*b.Q.diagonal()).sum(-1)+14400*(d*d).sum(-1))
            if old:
                c=c+.5*(y*y*b.G.diagonal()).sum(-1)
            else:
                def g(z):return (z>0).astype(float)+z/.02+.25*(z/.02)**2
                c=c+g(peak)-g(mem[:,None,None])
            target=c.mean(-1)
            err=(abs(q-target)/(1+abs(target))).max()
            worst=max(worst,err)
            np.testing.assert_allclose(q,target,atol=2e-5,rtol=2e-5)
    print('CPU/CUDA forecast scores verified',worst,flush=True)
    return float(worst)

def measures(d):
    h,p,k=d['hit'],d['peak'],d['effort']
    price=h+p/.02+.25*(p/.02)**2+.4*k
    s=p.sum()/h.sum()
    return {'joint_loss':(price.mean(),price),'success_pp':(100*(1-h.mean()),-100*h),
            'conditional':(s,(p-s*h)/h.mean()),'effort':(k.mean(),k),'mean_peak':(p.mean(),p)}

def pairs(d1,d2,name,ref):
    assert np.array_equal(d1['route'],d2['route'])
    a=measures(d1)
    b=measures(d2)
    # Four prespecified comparisons within each contrast, plus descriptive mean peak.
    out=[]
    for metric,(ma,va) in a.items():
        mb,vb=b[metric]
        se=(va-vb).std(ddof=1)/np.sqrt(len(va))
        z=ndtri(1-.05/(2*(4 if metric!='mean_peak' else 1)))
        out.append(dict(method=name,reference=ref,metric=metric,diff=ma-mb,relative=ma/mb-1,
                        se=se,lo=ma-mb-z*se,hi=ma-mb+z*se))
    return out

def row(name,sim,elapsed):
    o=summary(name,sim)
    o.update(joint_loss=measures(sim)['joint_loss'][0],seconds=elapsed)
    print(name, 'n',o['n'],'hits',o['hits'],'S',round(100-100*o['risk'],4),'cond',round(o['conditional'],6),
          'K',round(o['effort'],6),'J',round(o['joint_loss'],6),'sec',round(elapsed,2),flush=True)
    return o

def calibrate(a,kernel):
    data=inputs(CAL,450861,a.paths)
    rows=[row('MM',verify_replay(data,CAL,'MM'),0)]
    for scale,center in [(0,0),(150,.5),(800,.5),(4000,.5),(800,.85),(4000,.85),(800,.2),(4000,.2)]:
        name='L%d_C%g'%(scale,center)
        ctrl=Shooting(kernel,scale,center,a.iters,a.samples)
        t=time.perf_counter()
        result=simulate(data,ctrl)
        rows.append(row(name,result,time.perf_counter()-t))
        save(a.out/'results.csv',rows)
    print('Lowest joint loss on calibration:',min(rows[1:],key=lambda x:x['joint_loss'])['method'])

def controllers(a,kernel):
    common=(kernel,a.scale,a.center)
    return {
        'mpc_old_score':Shooting(*common,a.iters,a.samples,old=True),
        'mpc_joint':Shooting(*common,a.iters,a.samples),
        'rollout':Shooting(*common,0,a.samples),
        'mpc_more':Shooting(*common,4,512),
    }

def weights():
    lock=readjson(CONF/'lock.json')
    assert lock['models']=={p.name:digest(p) for p in WEIGHTS.glob('*.npz')}
    assert lock['weights']==[1.,.25,.4,0.]
    return Net(WEIGHTS)

def compare(a,kernel):
    ctrls=controllers(a,kernel)
    names=['MM','joint',*ctrls]
    nn=weights()
    if a.fresh:
        from beam_peak_eval import base_batch,three_beam,Cov
        three_beam.routes=[beam(i) for i in range(3)]
        ref=Cov(8,300)
    else:
        assert a.samples==128
    totals={tag:0. for tag in names}
    for i in range(a.parts):
        seed=(a.fresh or 927453)+1009*i
        dst=a.out/f'part{i}'
        dst.mkdir()
        src=BASE/f'part{i}'
        if a.fresh:
            src=dst/'inputs'
            base_batch(src,seed,8192,ref)
        data=inputs(src,seed)
        mm=verify_replay(data,src,'MM')
        if not a.fresh:
            master=CONF/f'part{i}'
            old=read(master/'MM.npz')
            np.testing.assert_allclose(mm['peak'],old['peak'],atol=1e-12)
            joint=verify_replay(data,master,'joint')
        else:
            t=time.perf_counter()
            joint=simulate(data,nn)
            totals['joint']+=time.perf_counter()-t
        record(dst,'MM',mm)
        record(dst,'joint',joint)
        for tag,ctrl in ctrls.items():
            t=time.perf_counter()
            result=simulate(data,ctrl)
            totals[tag]+=time.perf_counter()-t
            use=result['actions']
            assert np.max(np.abs(use*12/1.1-np.round(use*12/1.1)))<2e-6
            record(dst,tag,result)
            # Additional float64 replay checks every saved action and monitor event.
            verify_replay(data,dst,tag)
            print('evaluated',i,tag,'cumulative seconds',round(totals[tag],2),flush=True)
        # At the final decision there is no remaining cost and the first 128
        # paths agree, so both optimizations coincide for a common state.
        for r in range(3):
            k=beam(r).N-1
            x=data[1][:100]
            m=np.zeros(len(x))
            u=nn.action(r,k,x,m)
            v=ctrls['mpc_joint'].action(r,k,x,m)
            np.testing.assert_allclose(u,v,atol=1e-6)
        del data
    out=join(a.out,names)
    save(a.out/'results.csv',[row(tag,v,totals[tag]) for tag,v in out.items()])
    tests=[('joint','mpc_joint'),('mpc_joint','mpc_old_score'),('joint','mpc_more'),
           ('joint','rollout'),('mpc_joint','MM'),('joint','MM'),('mpc_more','mpc_joint'),
           ('mpc_old_score','MM')]
    stats=[]
    for new,ref in tests:
        stats.extend(pairs(out[new],out[ref],new,ref))
    save(a.out/'paired.csv',stats)
    save(a.out/'batches.csv',[dict(part=i,**summary(tag,read(a.out/f'part{i}'/(tag+'.npz'))))
                              for i in range(a.parts) for tag in names])

def timing(a,kernel):
    # Common initial states at the three positions; no trajectory batching.
    data=inputs(CAL,450861,512)
    ctrls=controllers(a,kernel)
    ctrls['joint']=weights()
    ctrls['joint_more']=Net(WEIGHTS,quad=512)
    ctrls['mpc_512_two']=Shooting(kernel,a.scale,a.center,2,512)
    rng=np.random.default_rng(278811)
    jobs=[(r,k) for r in range(3) for k in range(beam(r).N)]
    rst=[]
    for tag,ctrl in ctrls.items():
        for r,k in jobs:
            ctrl.action(r,k,data[1][:1],np.zeros(1))
    torch.cuda.synchronize()
    for i in range(8):
        for r,k in rng.permutation(jobs):
            x=data[1][i:i+1]
            m=np.zeros(1)
            for tag in rng.permutation(list(ctrls)):
                start=time.perf_counter_ns()
                u=ctrls[tag].action(int(r),int(k),x,m)
                duration=(time.perf_counter_ns()-start)/1000
                rst.append(dict(method=tag,route=r,step=k,rep=i,us=duration))
    save(a.out/'raw.csv',rst)
    rows=[]
    for tag in ctrls:
        vals=[v['us'] for v in rst if v['method']==tag]
        rows.append(dict(method=tag,n=len(vals),median_us=np.median(vals),p95_us=np.quantile(vals,.95)))
        print(rows[-1],flush=True)
    save(a.out/'timing.csv',rows)

def more(a,kernel):
    # Exploratory integration sensitivity. Keep the original weights and actuation grid.
    weights()
    ctrl=Net(WEIGHTS,quad=512)
    t=time.perf_counter()
    for i in range(a.parts):
        dst=a.out/f'part{i}'
        dst.mkdir()
        source=a.source/f'part{i}'
        inp=source/'inputs' if a.fresh else BASE/f'part{i}'
        data=inputs(inp,(a.fresh or 927453)+1009*i)
        result=simulate(data,ctrl)
        record(dst,'joint_more',result)
        verify_replay(data,dst,'joint_more')
        print('verified 512-point neural feedback',i,len(data[1]),flush=True)
        del data
    q=join(a.out,['joint_more'])['joint_more']
    save(a.out/'results.csv',[row('joint_more',q,time.perf_counter()-t)])
    out=join(a.source,['joint','mpc_more'])
    stats=[]
    for ref,data in out.items():
        stats.extend(pairs(q,data,'joint_more',ref))
    save(a.out/'paired.csv',stats)

def fixed(a,kernel):
    # Exploratory sensitivity. Increase only the quadrature size of the two-round search.
    ctrl=Shooting(kernel,a.scale,a.center,2,512)
    for name,parts,seed in [('fresh',1,3705411),('paired',4,927453)]:
        dest=a.out/name
        tag='mpc_512_two'
        for i in range(parts):
            folder=dest/f'part{i}'
            folder.mkdir(parents=True)
            inp=a.source/name/f'part{i}'/'inputs' if name=='fresh' else BASE/f'part{i}'
            data=inputs(inp,seed+1009*i)
            result=simulate(data,ctrl)
            record(folder,tag,result)
            verify_replay(data,folder,tag)
            print('512 two-round replay checked',name,i,flush=True)
            del data
        q=join(dest,[tag])[tag]
        stats=[]
        refs=join(a.source/name,['mpc_joint','mpc_more','joint'])
        refs.update(join(a.source/(name+'_more'),['joint_more']))
        for ref,raw in refs.items():
            stats.extend(pairs(raw,q,ref,tag))
        save(dest/'results.csv',[row(tag,q,0)])
        save(dest/'paired.csv',stats)

def audit(a):
    # Independent all-path calculation from zero-input motion + impulse responses.
    root=a.source
    rows=[]
    combined=[]
    b8=beam(0)
    bounds=np.full((3,128,4),np.inf)
    for i in range(3):
        b=beam(i)
        bounds[i,:8*b.N]=b.fine.reshape(-1,4)
    for name,npart,seed in [('paired',4,927453),('fresh',1,3705411)]:
        for i in range(npart):
            f=root/name/f'part{i}'
            data=f/'inputs' if name=='fresh' else BASE/f'part{i}'
            b,x,w,rid=inputs(data,seed+1009*i)
            inp=np.zeros((64,16))
            z=np.empty((len(x),128,4))
            z8=np.empty_like(z)
            m,m8=[],[]
            for l in range(128):
                x=x@b.Fs.T+w[l]
                z[:,l]=x@b.C.T-bounds[rid,l]
                z8[:,l]=x[:,:8]@b8.C.T-bounds[rid,l]
                inp=b.Fs@inp
                inp[:,l//8]+=b.Ds
                m.append(b.C@inp)
                m8.append(b8.C@inp[:8])
            for p in [*sorted(f.glob('*.npz')),root/(name+'_more')/f'part{i}'/'joint_more.npz',
                      root/'fixed'/name/f'part{i}'/'mpc_512_two.npz']:
                v=read(p)
                np.testing.assert_array_equal(v['route'],rid)
                u=v['actions'][:,:16]
                assert not v['actions'][:,16:].any() and np.abs(u).max()<=1.1000001
                assert not u[np.arange(16)[None,:]>=v['steps'][:,None]].any()
                d=np.maximum((z+(u@np.vstack(m).T).reshape(z.shape)).max((1,2)),0)
                d8=np.maximum((z8+(u@np.vstack(m8).T).reshape(z8.shape)).max((1,2)),0)
                np.testing.assert_array_equal(d>0,v['hit'])
                np.testing.assert_allclose(d,v['peak'],atol=2e-12,rtol=0)
                np.testing.assert_allclose(d8,v['peak8'],atol=2e-12,rtol=0)
                np.testing.assert_allclose(.009*(u*u).sum(1),v['effort'],atol=1e-12,rtol=0)
                rows.append(dict(set=name,part=i,method=p.stem,n=len(d),hits=int((d>0).sum()),
                    max_error=float(np.max(abs(d-v['peak']))),max_error8=float(np.max(abs(d8-v['peak8'])))))
            print('checked',name,i,flush=True)
            del w,z,z8
        for folder in (root/name,root/(name+'_more'),root/'fixed'/name):
            import csv
            with (folder/'results.csv').open(encoding='utf-8') as fin:
                for stat in csv.DictReader(fin):
                    method=stat['method']
                    d=join(folder,[method])[method]
                    values=measures(d)
                    for k in ('effort','joint_loss','conditional','mean_peak'):
                        np.testing.assert_allclose(float(stat[k]),values[k][0],atol=1.e-12)
                    np.testing.assert_allclose(float(stat['risk']),d['hit'].mean(),atol=1.e-12)
                    combined.append(dict(set=name,method=method,n=len(d['hit']),failures=int(d['hit'].sum()),
                                         **{key:v[0] for key,v in values.items()}))
    save(a.out/'checks.csv',rows)
    save(a.out/'all.csv',combined)
    print('Max error',max(r['max_error'] for r in rows))

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','calibrate','compare','time','more','fixed','audit'])
    p.add_argument('--source',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--scale',type=float,default=150.)
    p.add_argument('--center',type=float,default=.5)
    p.add_argument('--iters',type=int,default=2,choices=range(9))
    p.add_argument('--samples',type=int,default=128,choices=(128,256,512,1024))
    p.add_argument('--paths',type=int,default=2048)
    p.add_argument('--parts',type=int,default=4,choices=range(1,5))
    p.add_argument('--fresh',type=int,default=0)
    a=p.parse_args(argv)
    if a.mode in ('fixed','more','audit') and not a.source:
        p.error('--source is required for this operation')
    if a.mode in ('compare','time') and (a.samples!=128 or a.iters!=2):
        p.error('The specified comparison and timing protocol uses 128 samples and 2 search rounds')
    a.out.mkdir(exist_ok=False,parents=True)
    torch.set_float32_matmul_precision('highest')
    t=time.perf_counter()
    meta=metadata()
    meta.update(gpu=torch.cuda.get_device_name(),quad=QUAD,test=[(a.fresh or 927453)+1009*i for i in range(a.parts)],
                calibration=450861,seed_search='623377+37*k+17*r',seed_permutation='92814+831*k',
                seed_tail='628420+731*k+i',settings={k:str(v) for k,v in vars(a).items()})
    if a.mode in ('fixed','audit'):
        meta['test']=[927453+1009*i for i in range(4)]+[3705411]
    if a.mode in ('more','fixed'):
        meta['forecast_samples']=512
    if a.mode=='time':
        meta['seed_timing']=278811
    for f in [CU,*[CU.with_name(v+'.py') for v in ('compare','three_beam','three_models','lift_hybrid')]]:
        meta['sha256'][f.name]=digest(f)
    write_json(a.out/'meta.json',meta)
    if a.mode=='audit':audit(a)
    else:
        kernel=Kernel()
        meta['score_check']=check(kernel)
    if a.mode=='calibrate':calibrate(a,kernel)
    elif a.mode=='compare':compare(a,kernel)
    elif a.mode=='more':more(a,kernel)
    elif a.mode=='fixed':fixed(a,kernel)
    elif a.mode=='time':timing(a,kernel)
    meta['elapsed_s']=time.perf_counter()-t
    write_json(a.out/'meta.json',meta)
