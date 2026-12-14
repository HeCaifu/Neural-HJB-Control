"""Independent path batch and the projected gradient actually used inside the one-step solve."""
from beam_net_eval import (Controller, load, arguments, probes, refdirs, read, save,
                           beam, metadata, write_json, np, torch, R, PATHS, hashlib)
from beam_stage1 import MPC
from beam_net_report import ratio, diff
from beam_grid import Table, device_info
from argparse import Namespace


def directional(table,b,k,x,u,h):
    # Grid W(y) = E[V(F y + noise)]. Shift y = x + F^-1 D u before differentiation.
    y = x+u[:,None]*np.linalg.solve(b.F,b.D)
    f = table.value_at(table.post[k],y,table.vec([-h,h])).cpu().numpy()
    return (f[:,1]-f[:,0])/(2*h)


def rel(z,t):
    return float(np.linalg.norm(z-t)/np.linalg.norm(t))


@torch.inference_mode()
def main(argv):
    args = arguments(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    seed = 428903
    log = dict(**metadata(),grid_build=device_info('cuda'),seed=seed,paths=PATHS,cases={})
    rows = []
    for case in args.cases:
        b = beam(case)
        noise = b.noise(PATHS,seed)
        base = 'det' if case=='mild' else 'gauss'
        ctl = MPC(b,base=='gauss')
        bench = b.simulate(noise,ctl)
        assert max(i['max_gap'] for i in ctl.stats)<1e-9
        table = Table(b,49,Namespace(radius=4.5,gh=7,na=25,device='cuda'))
        val,_ = table.backward(probe=False)
        ref = read(refdirs(b)[0]/'49.json')
        assert abs(val-ref['V0'])<1e-6
        grid = b.simulate(noise,table.act)
        check = dict(noise_hash=hashlib.sha256(noise.tobytes()).hexdigest(),
                     grid_outside=table.outside,grid_cost=grid['cost'].mean(),
                     grid_hit=grid['hit'].mean(),baseline=base,
                     baseline_cost=bench['cost'].mean(),baseline_hit=bench['hit'].mean())
        obs = np.array(ref['probes'])[:,-1].reshape(4,128)
        target,smaller = [],[]
        for (k,x),u in zip(probes(b),obs):
            target.extend(directional(table,b,k,x,u,.005*b.sig))
            smaller.extend(directional(table,b,k,x,u,.0025*b.sig))
        target = np.array(target)
        check['half_step_gradient_change'] = rel(np.array(smaller),target)
        del table
        arrays = dict(grid_cost=grid['cost'],grid_hit=grid['hit'],baseline_cost=bench['cost'],
                      baseline_hit=bench['hit'],dgrid=target)
        for method in ['value','direct']:
            derrors,cost,hits = [],[],[]
            for s in args.seeds:
                ctrl = Controller(b,load(args.root,method,f'{case}_{s}'),method)
                data = b.simulate(noise,ctrl)
                cost.append(data['cost'])
                hits.append(data['hit'])
                if method=='value':
                    pred = []
                    for (k,x),u in zip(probes(b),obs):
                        B = ctrl.backups[k]
                        z,v = x/b.sig,u/b.sig
                        pos,_ = B.gaussian(z@B.fw+B.t+v[:,None]*B.dw)
                        pred.extend(b.sig*((B.H-b.h*R)*v+B.H*(z@B.K)+pos@B.da+B.dlin))
                    derrors.append(rel(np.array(pred),target))
                    arrays[f'dnet_{s}'] = np.array(pred)
            arrays[method+'_cost'] = np.array(cost)
            arrays[method+'_hit'] = np.array(hits)
            cost,hits = np.mean(cost,axis=0),np.mean(hits,axis=0)
            r = dict(case=case,method=method,base=base,cost=cost.mean(),hit=hits.mean(),
                     dcontinuation_rel=np.mean(derrors) if derrors else '')
            ratio(r,'retained',bench['cost']-cost,bench['cost']-grid['cost'])
            ratio(r,'excess',cost-grid['cost'],grid['cost'])
            diff(r,'hit_delta',100*(hits-grid['hit']))
            rows.append(r)
            print(case,method,r['retained'],r['excess'],r['dcontinuation_rel'],flush=True)
        np.savez_compressed(args.out/(case+'.npz'),**arrays)
        log['cases'][case] = check
        save(args.out/'fresh.csv',rows)
        write_json(args.out/'run.json',log)
