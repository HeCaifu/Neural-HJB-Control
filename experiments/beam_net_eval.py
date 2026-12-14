"""Held-out phase-one probe and paired closed-loop checks. No model fitting."""
from beam_stage2 import (CASES, SEEDS, N, beam, metadata, unpack, Backup, R, PENALTY,
                         write_json, Path, np, torch, argparse, hashlib, time)
from beam_stage1 import summary
from beam_report import read, save


GRID = Path('results/windows_rtx5060laptop_cuda128/20261213_beam_stage1_n16_p8192_d4_v1')
BASE = Path('results/windows_ryzen7h260_cpu/20261213_beam_stage1_n16_p8192_v1')
TEST_SEED,PATHS = 637219,8192


def refdirs(b):
    tag = f'd4_s{b.sig:g}_c{b.cap:g}'
    return GRID/tag, BASE/tag


def probes(b):
    rng = np.random.default_rng(41729)
    for k in [12,8,4,0]:
        yield k,rng.uniform(-1,1,(128,4))*np.repeat(b.sd,2)


def load(root,method,key):
    with np.load(root/method/(key+'.npz')) as d:
        return unpack(d)


class Controller:
    """Independent NumPy inference with fixed coefficients, including input clipping."""
    def __init__(self,b,layers,method):
        self.b,self.layers,self.method = b,layers,method
        if method=='value':
            self.backups = [Backup(b,k,layers[k+1] if k<N-1 else None) for k in range(N)]
        else:
            assert method=='direct'

    def __call__(self,k,x):
        b = self.b
        z = x/b.sig
        if self.method=='value':
            u = self.backups[k].evaluate(z)*b.sig
        else:
            w,t,a,l,c = self.layers[k]
            u = (np.maximum(z@w.T+t,0.)**2@a+z@(l-b.K[k])+c)*b.sig
        return np.clip(u,-b.cap,b.cap)

    def value(self,k,x):
        assert self.method=='value'
        b = self.b
        z = x/b.sig
        w,t,a,l,c = self.layers[k]
        h = np.maximum(z@w.T+t,0.)
        p = np.maximum(x@b.C.T-b.edges[k],0.)
        coeff = b.weights[k]*PENALTY
        V = .5*np.sum((x@b.P[k])*x,axis=1)+b.offset[k]+coeff*(p*p).sum(1)
        V += b.sig**2*((h*h)@a+z@l+c)
        grad = x@b.P[k]+2*coeff*(p@b.C)+b.sig*((h*(2*a))@w+l)
        return V,grad@b.b


def verify(ctrl,k,x):
    """Double-precision autodiff check and independent action sweep on test points."""
    b = ctrl.b
    w,t,a,l,c = map(torch.as_tensor,ctrl.layers[k])
    X = torch.tensor(x,requires_grad=True)
    z = X/b.sig
    residual = torch.relu(z@w.T+t).square()@a+z@l+c
    if ctrl.method=='direct':
        y = (residual*b.sig-X@torch.tensor(b.K[k])).clamp(-b.cap,b.cap)
        err = float(np.max(abs(y.detach().numpy()-ctrl(k,x))))
        assert err<1e-10
        return dict(implementation_error=err)
    V = .5*(X@torch.tensor(b.P[k])*X).sum(1)+b.offset[k]+residual*b.sig**2
    V += b.weights[k]*PENALTY*torch.relu(X@torch.tensor(b.C.T)-torch.tensor(b.edges[k])).square().sum(1)
    g = torch.autograd.grad(V.sum(),X)[0]@torch.tensor(b.b)
    v0,g0 = ctrl.value(k,x)
    err = max(np.abs(g.numpy()-g0).max(),np.abs(V.detach().numpy()-v0).max())
    assert err<1e-10
    z = x/b.sig
    backup = ctrl.backups[k]
    u = ctrl(k,x)/b.sig
    # Direct comparison against 129 feasible controls. Test the derivative by differences.
    def objective(v):
        m = z@backup.fw+backup.t+v[:,None]*backup.dw
        pos,cdf = backup.gaussian(m)
        value = .5*backup.H*(v+z@backup.K)**2+(m*pos+cdf*backup.s**2)@backup.a
        return value+v*backup.dlin,backup.H+cdf@backup.dda
    a0 = objective(u)[0]
    g = (objective(u+1e-5)[0]-objective(u-1e-5)[0])/(2e-5)
    violation = np.max(abs(u-np.clip(u-g,-backup.cap,backup.cap)))
    alt = [objective(np.full(len(x),act)) for act in np.linspace(-backup.cap,backup.cap,129)]
    vmin = np.min([v for v,_ in alt],axis=0)
    return dict(implementation_error=float(err),projected_residual=float(violation),
                min_curvature=float(np.min([h for _,h in alt])),
                worse_than_sweep=float(max(0.,(a0-vmin).max())*b.sig**2))


def evaluate(b,ctrl,ref,noise):
    checks,values = [],[]
    info = {}
    if ctrl.method=='value':
        info['V0'] = float(ctrl.value(0,np.zeros((1,4)))[0][0])
        info['V0_rel'] = info['V0']/ref['V0']-1
    for k,x in probes(b):
        checks.append(verify(ctrl,k,x))
        u = ctrl(k,x)
        values.append(np.column_stack((*ctrl.value(k,x),u)) if ctrl.method=='value' else u[:,None])
    for key in checks[0]:
        info[key] = (min if key=='min_curvature' else max)(r[key] for r in checks)
    pred = np.vstack(values)
    true = np.array(ref['probes'])[:,-pred.shape[1]:]
    keys = ['value','projected','action'][-pred.shape[1]:]
    for j,name in enumerate(keys):
        info[name+'_rel'] = np.linalg.norm(pred[:,j]-true[:,j])/np.linalg.norm(true[:,j])
        info[name+'_rmse'] = np.sqrt(np.mean((pred[:,j]-true[:,j])**2))
    info['action_unsat_rel'] = (np.linalg.norm((pred[:,-1]-true[:,-1])[abs(true[:,-1])<b.cap-1.e-6])
                               /np.linalg.norm(true[:,-1][abs(true[:,-1])<b.cap-1.e-6]))
    raw = b.simulate(noise,ctrl)
    return {k:v for k,v in raw.items() if v.ndim==1},pred,info


def arguments(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--cases',nargs='+',default=list(CASES),choices=CASES)
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    return p.parse_args(argv)


def main(argv):
    args = arguments(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    meta = dict(**metadata(),probe_seed=41729,test_seed=TEST_SEED,paths=PATHS,
                models={},grid=str(GRID),baselines=str(BASE))
    rows = []
    for case in args.cases:
        b = beam(case)
        noise = b.noise(PATHS,TEST_SEED)
        gp,bp = refdirs(b)
        model = read(gp/'model.json')
        assert model==read(bp/'model.json')
        assert model['noise_hash']==hashlib.sha256(noise.tobytes()).hexdigest()
        for k,v in b.info().items():
            assert np.allclose(model[k],v,atol=1e-12,rtol=1e-12)
        ref = read(gp/'49.json')
        for seed in args.seeds:
            key = f'{case}_{seed}'
            for method in ['value','direct']:
                run = read(args.root/method/'run.json')
                entry = run['fits'][key]
                tag = method+'_'+key
                meta['models'][tag] = hashlib.sha256((args.root/method/(key+'.npz')).read_bytes()).hexdigest()
                t = time.perf_counter()
                ctrl = Controller(b,load(args.root,method,key),method)
                raw,probe,details = evaluate(b,ctrl,ref,noise)
                np.savez_compressed(args.out/(tag+'.npz'),**raw,probes=probe)
                row = dict(case=case,seed=seed,method=method,train_s=entry['seconds'],
                           params=entry['parameters'],**summary(raw),**details,eval_s=time.perf_counter()-t)
                rows.append(row)
                print(tag,round(row['cost'],8),round(row['hit'],5),
                      {k:round(v,6) for k,v in details.items() if k.endswith('_rel')},flush=True)
    save(args.out/'runs.csv',rows)
    write_json(args.out/'run.json',meta)
