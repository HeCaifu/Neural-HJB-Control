"""Independent common-environment replay and paired intervals for the two beam experiments."""
from beam_modes import ModalBeam, Beam, N, metadata, write_json
from beam_stage2 import SEEDS
from pathlib import Path
from scipy.linalg import block_diag
import numpy as np
import hashlib, json, argparse, csv

def read(folder):
    return json.loads((folder/'run.json').read_text(encoding='utf8'))


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def white(n,seed,d):
    return [sha(np.random.default_rng(seed+100003*i).standard_normal((128,n,4))) for i in range(0,d,4)]


def plants():
    return {'primary':(Beam(4,.36,1.1,N,8),4096,964703),
            'fresh':(Beam(4,.36,1.1,N,8),8192,527541),
            'cal':(Beam(4,.36,1.1,N,8),1536,812973),
            'high':(ModalBeam(64),4096,964703)}


def audit(args):
    out=dict(**metadata(),batches={})
    for name,(b,n,seed) in plants().items():
        out['batches'][name]=dict(white=white(n,seed,b.d),hash=sha(b.noise(n,seed)),seed=seed,n=n)
        np.savez_compressed(args.out/(name+'.npz'),**{s:getattr(b,s) for s in ['Fs','Ds','Ls','C']})
    write_json(args.out/'run.json',out)


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--audit',action='store_true')
    for s in ['net','mpc','modes']:
        p.add_argument('--'+s,type=Path)
    args=p.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    if args.audit:
        return audit(args)
    report(args)

def bridge(b,noise,seed=619877):
    # Conditional Gaussian bridge: subdivide each held-input step without
    # changing the coarse innovation. The same refinement is used for all policies.
    fine=Beam(4,b.sig,b.cap,N,b.sub*4)
    F,L=fine.Fs,fine.Ls
    mats=np.stack([np.linalg.matrix_power(F,j) for j in (3,2,1,0)])
    var=b.Ls@b.Ls.T
    Q=L@L.T
    np.testing.assert_allclose(sum(a@Q@a.T for a in mats),var,atol=1e-12)
    gain=[np.linalg.solve(var,a@Q) for a in mats]
    rng=np.random.default_rng(seed)
    out=np.empty((len(noise)*4,noise.shape[1],4))
    for i,dw in enumerate(noise):
        raw=rng.standard_normal((4,len(dw),4))@L.T
        rest=dw-sum(z@A.T for z,A in zip(raw,mats))
        block=out[4*i:4*i+4]
        for j in range(4):
            block[j]=raw[j]+rest@gain[j]
        np.testing.assert_allclose(sum(z@A.T for z,A in zip(block,mats)),dw,atol=1e-11)
    return fine,out


def save_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare(a,b):
    out={}
    for key in ('hit','cost','effort','hit512'):
        if key not in a or key not in b:
            continue
        x,y=a[key],b[key]
        if key.startswith('hit'):
            value=(x-y).mean()
            v=x-y
            k=key+'_pp'
        else:
            ratio=x.mean()/y.mean()
            value=ratio-1
            v=(x-ratio*y)/y.mean()
            k=key+'_pct'
        half=1.96*v.std(ddof=1)/np.sqrt(len(v))
        out.update({k:100*value,k+'_lo':100*(value-half),k+'_hi':100*(value+half)})
    return out


def report(args):
    ex,mp,mo=args.net,args.mpc,args.modes
    meta=dict(**metadata(),batches={},bridge_seed=619877)
    auditv=read(ex/'audit')['batches']
    table,pairs=[],[]
    for name,(b,n,seed) in plants().items():
        audit_row=auditv[name]
        assert audit_row['white']==white(n,seed,b.d)
        with np.load(ex/'audit'/(name+'.npz')) as saved:
            errs={k:float(abs(saved[k]-getattr(b,k)).max()) for k in saved.files}
        assert max(errs.values())<1e-10
        noise=b.noise(n,seed)
        digest=sha(noise)
        info=dict(seed=seed,n=n,white_match=True,operator_max_abs=errs,cpu_hash=digest,
                  original_hash=audit_row['hash'],max_replay_cost_diff=0.,replayed=0)
        meta['batches'][name]=info
        if name=='cal':
            continue
        high=name=='high'
        if not high:
            dense,refined=bridge(b,noise)
        records={}
        def take(tag,files,match,rerun=False):
            assert match==(audit_row['hash'] if rerun else digest)
            values=[]
            for f in files:
                with np.load(f) as src:
                    a=src['actions']
                    assert a.shape==(N,n) and np.max(abs(a))<=b.cap+1e-9
                    r={k:src[k] for k in ('cost','hit','effort','sat','peak','node_hit')}
                    if rerun:
                        raw=b.simulate(noise,lambda k,x:a[k])
                        np.testing.assert_array_equal(r['hit'],raw['hit'])
                        err=float(abs(r['cost']-raw['cost']).max())
                        assert err<1e-9,err
                        info['max_replay_cost_diff']=max(err,info['max_replay_cost_diff'])
                        info['replayed']+=1
                        r={k:raw[k] for k in r}
                    if not high:
                        fine=dense.simulate(refined,lambda k,x:a[k])
                        np.testing.assert_allclose(fine['cost'],r['cost'],atol=1e-10)
                        assert (fine['hit']>=r['hit']).all()
                        r['hit512']=fine['hit']
                    values.append(r)
            records[tag]={k:np.mean([r[k] for r in values],0) for k in values[0]}
            means={k:float(x.mean()) for k,x in records[tag].items()}
            table.append(dict(batch=name,method=tag,n=n,**means,
                              min_rate=min(r['hit'].mean() for r in values),
                              max_rate=max(r['hit'].mean() for r in values)))
            print(name,tag,round(means['hit']*100,3),round(means['effort'],5),flush=True)
        if not high:
            for model in ('gauss','cov'):
                root=mp/('calibration_'+model)
                h=read(root)['tests'][name]['hash']
                for kind in ('base','tuned'):
                    tag=model+'_'+kind
                    take(tag,[root/f'{name}_{tag}.npz'],h)
            take('exit',[ex/name/f'roll_{s}.npz' for s in SEEDS],read(ex/name)['hash'],True)
            root=ex/'price_v2'
            take('priced',[root/f'{name}_{s}.npz' for s in SEEDS],read(root)['tests'][name]['hash'],True)
            if name=='primary':
                take('dense_rule',[ex/'fine'/f'roll_{s}.npz' for s in SEEDS],read(ex/'fine')['hash'],True)
            refs=['gauss_base','gauss_tuned','cov_tuned','exit']
        else:
            h=read(mo)['hash']
            for d in (4,8,16,32,64):
                take('cost_nn_'+str(d),[mo/f'd{d}_s{s}.npz' for s in SEEDS],h)
                take('cost_cov_'+str(d),[mo/f'cov_16_lq_{d}.npz'],h)
            for d in (4,8,64):
                root=ex/f'plant64_d{d}'
                take('exit_'+str(d),[root/f'roll_{s}.npz' for s in SEEDS],read(root)['hash'],True)
                for model in ('gauss','cov'):
                    root=mp/('transfer_'+model)
                    tag=model+'_'+str(d)
                    take(tag,[root/(tag+'.npz')],read(root)['hash'])
            refs=['cost_nn_4','cost_nn_8','cost_nn_16','cost_nn_64','cost_cov_64','exit_4','exit_8','cov_64','gauss_64']
        for key,val in records.items():
            for ref in refs:
                if key!=ref:
                    pairs.append(dict(batch=name,method=key,ref=ref,**compare(val,records[ref])))
        write_json(args.out/'run.json',meta)
        save_csv(args.out/'results.csv',table)
        save_csv(args.out/'paired.csv',pairs)

