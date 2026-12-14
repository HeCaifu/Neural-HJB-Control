"""Replay both networks using the same exogenous paths; verify the historical example."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
from beam_stage1 import limits
from beam_stage2 import unpack, SEEDS, beam
from beam_net_eval import Controller,PATHS,TEST_SEED,refdirs
from beam_logloss import OLD
from beam_report import save

def audit(root):
    info={}
    for case in ('middle','mild','tight'):
        b=beam(case)
        noise=b.noise(PATHS,TEST_SEED)
        h=hashlib.sha256(noise.tobytes()).hexdigest()
        for t in refdirs(b):
            assert h==json.loads((t/'model.json').read_text())['noise_hash']
        assert h==json.loads((root/case/'run.json').read_text())['noise_hash']
        for seed in SEEDS:
            for original in (True,False):
                path=OLD/'value'/f'{case}_{seed}.npz' if original else root/case/f'weights_{seed}.npz'
                with np.load(path) as f:
                    ctrl=Controller(b,unpack(f),'value')
                ref=OLD/'evaluate'/f'value_{case}_{seed}.npz' if original else root/case/f'paths_{seed}.npz'
                d=b.simulate(noise,ctrl)
                with np.load(ref) as a:
                    for k in ('node_hit','hit','peak','cost','effort','penalty'):
                        np.testing.assert_allclose(d[k],a[k],rtol=1e-9,atol=1.e-11)
                min_value=min(ctrl.value(k,x)[0].min() for k,x in enumerate(d['states']))
                info[f'{case}_{seed}_{original}']=dict(weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     min_state_value=min_value,noise_sha256=h)
                if case=='middle' and seed==113:
                    i=6216
                    v=b.x0.copy()
                    obs=[]
                    for j in range(len(noise)+1):
                        obs.append(v@b.C.T-limits(j*b.h/b.sub))
                        if j<len(noise):
                            v=b.Fs@v+b.Ds*d['actions'][j//b.sub,i]+noise[j,i]
                    if original:
                        edge=np.unravel_index(np.argmax(obs),np.array(obs).shape)[1]
                        old=np.array(obs)[:,edge]
                    else:
                        new=np.array(obs)[:,edge]
                        assert new.max()>0 and new[::8].max()<0
                        bank=np.loadtxt('paper/beam_control/data/trace.csv',delimiter=',',skiprows=1)
                        np.testing.assert_allclose(bank[:,2],old,atol=1.e-10)
                        save(root/'trace_log.csv',[dict(t=t,index=int(j),log_value=a,gauss=g,original=o)
                             for (t,j,o,g),a in zip(bank,new)])
                        print('example',new[80:89],flush=True)
        print(case,'paired replay OK',flush=True)
    (root/'replay.json').write_text(json.dumps(info,indent=2))
    print('min on-policy value',min(v['min_state_value'] for v in info.values()))

if __name__=='__main__':
    audit(Path(sys.argv[1]))
