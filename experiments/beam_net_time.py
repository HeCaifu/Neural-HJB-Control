"""Batch-one end-to-end actions on identical CPU states, including argmin when needed."""
import gc
from functools import lru_cache
from time import perf_counter_ns
import beam_stage1 as stage
from beam_net_eval import (Controller, load, arguments, probes, refdirs, read, save,
                           beam, metadata, write_json, np, torch, time)
from beam_grid import Table, pair_index, device_info


class CPUGrid:
    """NumPy implementation of phase one's 25-point scan and parabolic refinement."""
    def __init__(self,b):
        from argparse import Namespace
        cfg = Namespace(radius=4.5,na=25,gh=7,device='cuda')
        table = Table(b,49,cfg)
        v,_ = table.backward(probe=False)
        self.V0 = v
        self.post = [w.flatten().cpu().numpy() for w in table.post]
        self.delta,self.T,self.du = table.delta,table.T,table.du
        self.a = np.linspace(-b.cap,b.cap,25)
        self.offset = self.a**2*(.5*b.h*stage.R)
        self.inv_dx = 1/table.dx
        self.n = table.n
        self.bytes = sum(w.nbytes for w in self.post)

    def __call__(self,k,x):
        n = self.n
        z = (x[0]@self.T.T+4.5)*self.inv_dx
        i,p = pair_index(z[0:1],z[1]+self.a*self.delta[1],n)
        j,q = pair_index(z[2:3],z[3]+self.a*self.delta[3],n)
        vals = self.post[k][i[:,:,None]*(n*n)+j[:,None,:]]
        obj = ((vals*q[:,None,:]).sum(-1)*p).sum(-1)+self.offset
        l = int(obj.argmin())
        mid = min(max(l,1),len(self.a)-2)
        x0,y,z0 = obj[mid-1:mid+2]
        slope = .5*(z0-x0)
        h = x0+z0-2*y
        if h>0:
            r = max(-1.,min(1.,-slope/h))
            if y+r*(slope+.5*h*r)<obj[l]:
                return np.array([self.a[mid]+self.du*r])
        return self.a[l:l+1]


def bench(name,ctrl,x,case,seed):
    # Path order is important: both MPCs shift their previous plan forward.
    for i in range(3):
        for k in range(x.shape[0]):
            ctrl(k,x[k,i:i+1])
    times = np.empty((x.shape[1],x.shape[0]))
    us = np.empty_like(times)
    try:
        gc.disable()
        for i in range(len(times)):
            for k in range(x.shape[0]):
                state = x[k,i:i+1]
                before = perf_counter_ns()
                u = ctrl(k,state)
                times[i,k] = (perf_counter_ns()-before)*.001
                us[i,k] = u[0]
    finally:
        gc.enable()
    assert np.isfinite(us).all()
    print(case,name,seed,np.round(np.percentile(times,[50,95]),2),flush=True)
    row = dict(case=case,method=name,seed=seed,queries=times.size,
               p50_us=np.median(times),p95_us=np.percentile(times,95),
               mean_us=np.mean(times),p99_us=np.percentile(times,99))
    return row,times,us


def main(argv):
    args = arguments(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    meta = metadata()
    meta.update(grid_build=device_info('cuda'),queries_per_case=1024,seed=38411,results={})
    # Cache the deterministic prediction matrices for each remaining horizon.
    stage.condensed = lru_cache(maxsize=16)(stage.condensed)
    rows = []
    for case in args.cases:
        b = beam(case)
        def lqr(k,x):
            return np.clip(-x@b.K[k],-b.cap,b.cap)
        x = b.simulate(b.noise(64,38411),lqr)['states']
        tic = time.perf_counter()
        grid = CPUGrid(b)
        setup = time.perf_counter()-tic
        ref = read(refdirs(b)[0]/'49.json')
        assert abs(grid.V0-ref['V0'])<1e-6
        ugrid = np.array([grid(k,xj[None,:])[0] for k,xx in probes(b) for xj in xx])
        refu = np.array(ref['probes'])[:,-1]
        rel = np.linalg.norm(ugrid-refu)/np.linalg.norm(refu)
        assert rel<.001
        for k in range(b.N):
            stage.condensed(b,k)
        meta['results'][case] = dict(grid_action_rel=rel,grid_host_bytes=grid.bytes,grid_setup_s=setup)
        sample = {'states':x}
        def measure(name,func,seed=''):
            row,times,us = bench(name,func,x,case,seed)
            rows.append(row)
            sample[f'{name}{seed}_us'] = times
            sample[f'{name}{seed}_action'] = us
        measure('lqr',lqr)
        measure('grid',grid)
        for seed in args.seeds:
            for method in ['direct','value']:
                ctrl = Controller(b,load(args.root,method,f'{case}_{seed}'),method)
                measure(method,ctrl,seed)
                batch = np.stack([ctrl(k,v) for k,v in enumerate(x)]).T
                assert np.max(abs(batch-sample[f'{method}{seed}_action']))<1e-6
        for name,flag in [('det',False),('gauss',True)]:
            ctrl = stage.MPC(b,flag)
            measure(name,ctrl)
            assert max(s['max_gap'] for s in ctrl.stats)<1e-9
        del grid
        np.savez_compressed(args.out/(case+'.npz'),**sample)
        save(args.out/'timing.csv',rows)
        write_json(args.out/'run.json',meta)
