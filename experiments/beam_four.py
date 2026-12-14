"""Frozen design for the final four-controller experiment. See theory/beam_four_protocol.md."""
import beam_same as bs
from beam_peak import Joint, bank, channel, COST, weight_id, D0
from beam_peak_eval import Cov, ModalBeam
from three_models import PROFILES
from beam_same import (Net, inputs, simulate, read, record, readjson, route, verify_replay,
                       summary, metadata, save, write_json, digest, vec, GPU, U)
from pathlib import Path
import time, argparse, hashlib, numpy as np, torch
from functools import lru_cache

COEFS=[(1.,.25,w,0.) for w in [.16,.4,1.,2.5,6.25]]+[(.1,.25,w,0.) for w in [1.,2.5]]
METHODS=['mpc','value','policy','spline']
CAL=927453
TEST=8197301
NTEST=4
ACTIONS=25
SEED=194
PROTOCOL=Path('theory/beam_four_protocol.md')
PREV=GPU/'20261213_beam_same_v1'

def neural_file(root,i):
    return bs.WEIGHTS if i==1 else root/'value'/weight_id(COEFS[i])

def score(d):
    h=d['hit']
    p=d['peak']
    e=d['effort']
    return dict(n=len(h),success=100*(1-h.mean()),risk=h.mean(),cond=p.mean()/h.mean(),
        mean_peak=p.mean(),tail=100*np.mean(p>.04),p99=np.quantile(p,.99),K=e.mean(),
        J=np.mean(h+p/.02+.25*(p/.02)**2+.4*e))

def controller(root,name,i):
    if name=='mpc':return control_mpc(i)
    if name=='value':return Net(neural_file(root,i))
    if name=='policy':
        from beam_four_policy import Direct
        return Direct(root,i)
    if name in ('spline','dense'):
        from beam_four_spline import Interpolant
        return Interpolant(root,i,name)
    raise ValueError(name)

# Compile the identical feedback shooting code for the two current loss parameters.
@lru_cache(None)
def control_mpc(i):
    from unittest.mock import patch
    first,_,rho,_=COEFS[i]
    cu=bs.CU.read_text(encoding='utf8')
    assert cu.count('.0036f')==1 and cu.count('float(a==0.f && b>0.f)')==1
    cu=cu.replace('.0036f',f'{.009*rho:.10f}f').replace('float(a==0.f && b>0.f)',
            f'{first:.2f}f*float(a==0.f && b>0.f)')
    with patch.object(bs,'CU') as source:
        source.read_bytes.return_value=cu.encode()
        kernel=bs.Kernel()
    return bs.Shooting(kernel,150.,.5,2,512)

def prepare(a,part):
    seed=TEST+1009*part
    d=a.root/'holdout'/f'part{part}'
    if (d/'input.json').exists():return
    n=8192
    b=ModalBeam(64)
    b.N=21
    w=b.noise(n,seed)
    x=np.zeros((n,b.d))
    for k in range(4):
        u=np.clip(-x@b.K[k],-b.cap,b.cap)
        for j in range(8):x=x@b.Fs.T+u[:,None]*b.Ds+w[k*8+j]
    keep=(x@b.C.T<=np.minimum(bs.beam(0).edges[0],bs.beam(2).edges[0])).all(1)
    x=x[keep]
    mpc=Cov(8,300)
    scores=mpc.fork(x,False)[0]
    assert mpc.worst<2.001e-8
    d.mkdir(exist_ok=True)
    record(d,'start',dict(x=x,keep=keep,M=scores))
    write_json(d/'input.json',dict(n=len(x),test=seed,paths=n,hash=hashlib.sha256(w[32:,keep].tobytes()).hexdigest(),
                                   worst_kkt=mpc.worst))

def data_for(a,part):
    return inputs(a.root/'holdout'/f'part{part}',TEST+1009*part)

def calibrate(a):
    data=inputs(bs.BASE/'part0',CAL)
    for method in a.methods:
        dst=a.root/'cal'/method
        dst.mkdir(parents=True,exist_ok=True)
        rows=[]
        for i in a.ids:
            f=dst/f'c{i}.npz'
            if f.exists():
                d=read(f)
            elif i==1 and method in ('mpc','value'):
                old=(PREV/'paired'/'part0'/'joint.npz' if method=='value' else
                        PREV/'fixed'/'paired'/'part0'/'mpc_512_two.npz')
                d=verify_replay(data,old.parent,old.stem)
                record(dst,f'c{i}',d)
            else:
                if method=='value' and not (neural_file(a.root,i)/'fit2.csv').exists():
                    print('pending',i,flush=True)
                    continue
                ctrl=controller(a.root,method,i)
                d=simulate(data,ctrl)
                record(dst,f'c{i}',d)
                del ctrl
            np.testing.assert_array_equal(d['route'],data[-1])
            assert np.abs(d['actions']*12/1.1-np.rint(d['actions']*12/1.1)).max()<2.e-5
            s=score(d)
            print('cal',method,i,*[round(s[k],6) for k in ['success','cond','K']],flush=True)
            rows.append(dict(method=method,i=i,**s))
        if rows:save(a.out/f'{method}.csv',rows)

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('mode',choices=['cal','spline','policy','lock','test','timing','report','audit','check','crosscheck'])
    p.add_argument('--tag')
    p.add_argument('--ids',type=int,nargs='+',default=list(range(7)))
    p.add_argument('--methods',nargs='+',default=METHODS,choices=METHODS+['dense'])
    a=p.parse_args(argv)
    a.out=a.root/(a.tag or a.mode)
    a.out.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter()
    torch.set_float32_matmul_precision('highest')
    meta=metadata()
    meta.update(gpu=torch.cuda.get_device_name(),coef=COEFS,seed=SEED,cal=CAL,
          test=[TEST+1009*i for i in range(NTEST)],control_samples=dict(mpc=512,value=128,spline=128))
    for path in [PROTOCOL,bs.CU,*[bs.CU.with_name(v+'.py') for v in ('compare','three_models','three_beam','lift_hybrid')]]:
        meta['sha256'][path.name]=digest(path)
    meta['sha256']['beam_four.cu']=digest(Path(__file__).with_name('beam_four.cu'))
    write_json(a.out/'meta.json',meta)
    if a.mode=='cal':calibrate(a)
    elif a.mode=='policy':
        from beam_four_policy import train
        train(a)
    elif a.mode=='spline':
        from beam_four_spline import train
        train(a)
    else:
        import beam_four_score
        getattr(beam_four_score,a.mode)(a)
    meta['elapsed_s']=time.perf_counter()-t
    write_json(a.out/'meta.json',meta)
    print('Completed',a.mode,round(meta['elapsed_s'],2),flush=True)
