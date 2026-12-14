"""Calibrate, freeze, then confirm paired controllers on independent disturbances."""
import beam_same as bs
from beam_peak_eval import (Net,inputs,simulate,verify_replay,record,read,join,save,write_json,
                            readjson,summary,digest,vec,ModalBeam,Cov,three_beam)
from scipy.special import ndtri
from pathlib import Path
import torch, numpy as np
import csv,hashlib,time
SEEDS=[7813901+1009*i for i in range(4)]
ETA=[0,.002,.006,.018,.054]
PRIOR=bs.GPU/'20261213_beam_same_v1'
TARGET=(93.,.022)

def prepare(a):
    three_beam.routes=[bs.beam(i) for i in range(3)]
    mpc=Cov(8,300)
    for i,seed in enumerate(SEEDS):
        b=ModalBeam(64)
        b.N=21
        n=8192
        w=b.noise(n,seed)
        x=np.zeros((n,b.d))
        for k in range(4):
            u=np.clip(-x@b.K[k],-b.cap,b.cap)
            for j in range(8):
                x=x@b.Fs.T+u[:,None]*b.Ds+w[k*8+j]
        keep=(x@b.C.T<=np.minimum(bs.beam(0).edges[0],bs.beam(2).edges[0])).all(1)
        x=x[keep]
        s=mpc.fork(x,False)[0]
        folder=a.out/f'part{i}'
        folder.mkdir()
        record(folder,'start',dict(x=x,keep=keep,M=s))
        write_json(folder/'input.json',dict(n=len(x),test=seed,paths=n,hash=hashlib.sha256(w[32:,keep].tobytes()).hexdigest(),
                   worst_kkt=mpc.worst))
        print('prepared common inputs',seed,len(x),flush=True)
        del w


class FirstPrice:
    def __init__(self,kernel):
        self.kernel=kernel
        self.eta=0.
    def __call__(self,x,m,v,q,w,old):
        costs=self.kernel(x,m,v,q,w,old)
        return costs+self.eta*v[:,:,0].square() if self.eta else costs

class Controllers:
    def __init__(self):
        self.kernel=bs.Kernel()
        self.pool={}
        self.init={}
    def get(self,tag):
        family,budget,rounds,price=tag.split('_')
        key=family,budget,rounds
        if key not in self.pool:
            t=time.perf_counter()
            if family=='N':
                self.pool[key]=Net(bs.WEIGHTS,quad=int(budget))
            else:
                self.pool[key]=bs.Shooting(FirstPrice(self.kernel),150,.5,int(rounds),int(budget))
            torch.cuda.synchronize()
            self.init['_'.join(key)]=time.perf_counter()-t
        obj=self.pool[key]
        if family=='N':
            for step in obj.step:step.rho=.4+float(price)/.009
        else:obj.kernel.eta=float(price)
        return obj

def result(tag,d):
    row=summary(tag,d)
    n=row['n']
    h,p=d['hit'],d['peak']
    s=row['conditional']
    row.update(success=100*(1-h.mean()),se_success=100*h.std(ddof=1)/np.sqrt(n),
               se_cond=((p-s*h)/h.mean()).std(ddof=1)/np.sqrt(n),joint_loss=bs.measures(d)['joint_loss'][0])
    return row

def ok(row,z=0,target=TARGET):
    return bool(row['success']-z*row['se_success']>=target[0] and
                row['conditional']+z*row['se_cond']<=target[1])

def choose(rows):
    chosen={}
    for flag in ['N','M']:
        group=[q for q in rows if q['method'].startswith(flag)]
        for buffer in (1.,0.):
            candidates=[q for q in group if ok(q,buffer)]
            if candidates:
                name=min(candidates,key=lambda q:q['effort'])['method']
                chosen[flag]=dict(tag=name,buffer=buffer)
                break
        else:
            chosen[flag]=dict(tag=f'{flag}_128_{0 if flag=="N" else 2}_0',buffer=None)
    return chosen

def calibrate(a,meta):
    pool=Controllers()
    meta['score_check']=bs.check(pool.kernel)
    rows=[]
    data=inputs(bs.CAL,450861,4096)
    configs=[('M',128,2),('N',128,0),('M',512,2),('N',512,0),('M',128,0),('M',512,0),('M',512,4)]
    for family,budget,rounds in configs:
        for price in (ETA if rounds!=4 else [0,.006]):
            tag=f'{family}_{budget}_{rounds}_{price}'
            ctrl=pool.get(tag)
            start=time.perf_counter()
            d=simulate(data,ctrl)
            row=result(tag,d)
            row.update(seconds=time.perf_counter()-start,buffer_ok=ok(row,1.),point_ok=ok(row))
            if family=='N' and budget==128 and not price:
                saved=read(bs.CONF.parent/'screen5'/'area194_1_0.25_0.4_0.npz')
                np.testing.assert_allclose(d['actions'],saved['actions'],atol=1.e-6)
            if tag=='M_128_2_0':
                assert row['hits']==282
            record(a.out,tag,d)
            rows.append(row)
            print(tag,row['hits'],round(row['success'],3),round(row['conditional'],5),round(row['effort'],6),
                  ok(row,1),round(row['seconds'],2),flush=True)
            save(a.out/'cal.csv',rows)
    selected=choose(rows)
    finalist=list(dict.fromkeys([selected['N']['tag'],selected['M']['tag'],'N_128_0_0','M_128_2_0',
                                  'M_512_2_0','N_512_0_0']))
    write_json(a.out/'lock.json',dict(selected=selected,finalists=finalist,thresholds=TARGET,test=SEEDS,
                cal_sha256=digest(a.out/'cal.csv'),models={p.name:digest(p) for p in bs.WEIGHTS.glob('*.npz')}))
    meta['initialize_seconds']=pool.init
    print('frozen:',selected,flush=True)

def run(a,meta):
    meta.update(test=SEEDS,calibration=450861,eta=ETA,thresholds=TARGET)
    if a.mode=='prepare':prepare(a)
    elif a.mode=='calibrate':calibrate(a,meta)
    else:
        from beam_equal_report import run_final
        run_final(a,meta)
