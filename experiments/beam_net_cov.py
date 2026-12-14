"""Secondary comparison on the verified phase-one paths, with feedback covariance MPC."""
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch
import beam_stage1 as stage
from beam_net_time import bench
from beam_net_eval import (arguments, beam, metadata, refdirs, read, save, write_json,
                           np, hashlib, TEST_SEED, PATHS)
from beam_net_report import ratio, diff
from lift_mpc import CovarianceMPC


ARCHIVE = Path('results/windows_ryzen7h260_cpu/20261213_lift_cert_s16_p4096_v1')
original = stage.condensed


@lru_cache(maxsize=16)
def forecast(b,k):
    H,L,C,Z,_,w,margin = original(b,k)
    S = np.zeros_like(b.W)
    sd = []
    for i in range(k,b.N):
        closed = b.F-np.outer(b.D,b.K[i])
        S = closed@S@closed.T+b.W
        sd.extend(np.sqrt((b.C@S@b.C.T).diagonal()))
    return H,L,C,Z,np.array(sd),w,margin


def main(argv):
    args = arguments(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    info = dict(**metadata(),seeds=args.seeds,test_seed=TEST_SEED,paths=PATHS,
                timing_seed=38411,inputs={},checks={})
    def get(path):
        info['inputs'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as data:
            return {k:data[k] for k in data.files}
    rows = []
    for case in args.cases:
        b = beam(case)
        gp,bp = refdirs(b)
        path = ARCHIVE/f'paired8192_{b.sig:g}'
        run = read(path/'run.json')
        tag = bp.name
        check = run['results'][tag]
        assert run['paths']==PATHS and run['seed']==TEST_SEED
        assert check['noise_hash']==read(bp/'model.json')['noise_hash']==read(gp/'model.json')['noise_hash']
        assert check['max_solver_gap']<1e-9
        for name,h in run['source'].items():
            assert hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()==h
        original_data = get(path/(tag+'.npz'))
        cost,hit = original_data['cost'],original_data['hit']
        assert np.isclose(check['cost'],cost.mean()) and np.isclose(check['hit'],hit.mean())
        grid = get(gp/'49.npz')
        inputs = get(args.root/'timing'/(case+'.npz'))['states']
        ref = CovarianceMPC(b)
        expected = np.stack([ref(k,x) for k,x in enumerate(inputs)]).T
        for k in range(b.N):
            forecast(b,k)
        with patch.object(stage,'condensed',forecast):
            ctrl = stage.MPC(b,True)
            timing,us,actions = bench('cov',ctrl,inputs,case,'')
        err = float(np.max(abs(expected-actions)))
        assert err<1e-6 and max(i['max_gap'] for i in ctrl.stats)<1e-9
        info['checks'][case] = dict(noise_hash=check['noise_hash'],max_action_error=err,
                                     max_solver_gap=check['max_solver_gap'],timing=timing)
        np.savez_compressed(args.out/(case+'.npz'),us=us,actions=actions)
        for method in ('grid','value','direct'):
            data = [grid] if method=='grid' else [
                get(args.root/'evaluate'/f'{method}_{case}_{s}.npz') for s in args.seeds]
            c,h = [np.mean([obj[key] for obj in data],axis=0) for key in ('cost','hit')]
            row = dict(case=case,method=method,cov_cost=cost.mean(),cov_hit=hit.mean(),
                       cov_p50_us=timing['p50_us'],cov_p95_us=timing['p95_us'])
            ratio(row,'saved',cost-c,cost)
            diff(row,'hit_delta',100*(h-hit))
            ratio(row,'retained',cost-c,cost-grid['cost'])
            rows.append(row)
        save(args.out/'paired.csv',rows)
        write_json(args.out/'run.json',info)
