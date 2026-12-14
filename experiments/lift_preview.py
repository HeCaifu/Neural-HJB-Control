"""Pre-scheduled ablation: roll ahead only while changed future actuator limits are visible."""
from lift_hybrid import (beam,Plan,Network,SEEDS,N,CASES,layers,bounds,perf_counter,perf_counter_ns,
                         hashlib,Path,np,sys,scipy,torch,platform,subprocess,argparse,write_json)


class Preview:
    def __init__(self,b,net,cap,H):
        self.base=Network(b,net,cap,'one')
        self.plans={}
        for k in range(N):
            changed=[j for j in range(k+1,min(N,k+H)) if cap[j]!=b.cap]
            if changed:
                self.plans[k]=Plan(b,k,1+changed[-1]-k,'gauss',cap,net)
        self.last=None
        self.audit=True

    def __call__(self,k,x):
        if k not in self.plans:
            self.last=None
            return self.base(k,x)
        p=self.plans[k]
        v=None
        if self.last is not None:
            v=np.zeros((len(x),p.n))
            n=min(p.n,self.last.shape[1]-1)
            v[:,:n]=self.last[:,1:1+n]
        self.last=p.opt(x,v,self.audit)
        return self.last[:,0]


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--nets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cases',nargs='+',default=list(CASES),choices=CASES)
    p.add_argument('--paths',type=int,default=4096)
    p.add_argument('--seed',type=int,default=964703)
    p.add_argument('--bench',type=int,default=24)
    args=p.parse_args(argv)
    for case in args.cases:
        folder=args.out/case
        folder.mkdir(exist_ok=False,parents=True)
        b=beam(case)
        tic=perf_counter()
        cap=bounds(b,'limited')
        noise=b.noise(args.paths,args.seed)
        test=b.simulate(b.noise(32,76123),lambda k,x:np.clip(-x@b.K[k],-b.cap,b.cap))['states']
        meta=dict(command=subprocess.list2cmdline(['python',*sys.argv]),case=case,model=b.info(),python=sys.version,
                  platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
                  hash=hashlib.sha256(noise.tobytes()).hexdigest(),seed=args.seed,paths=args.paths,
                  timing_seed=76123,sources={},weights={},torch_threads=torch.get_num_threads())
        for file in ['lift_hybrid.py','lift_preview.py','beam_stage1.py','beam_stage2.py']:
            meta['sources'][file]=hashlib.sha256((Path(__file__).parent/file).read_bytes()).hexdigest()
        logs=[]
        for H in [2,4]:
            for seed in SEEDS:
                net=layers(args.nets,case,seed,'value')
                path=args.nets/'value'/f'{case}_{seed}.npz'
                meta['weights'][path.name+'value']=hashlib.sha256(path.read_bytes()).hexdigest()
                pre=perf_counter()
                ctrl=Preview(b,net,cap,H)
                setup=perf_counter()-pre
                start=perf_counter()
                data=b.simulate(noise,ctrl)
                assert (abs(data['actions'])<=cap[:,None]+1e-9).all()
                data['sat']=(abs(data['actions'])>=cap[:,None]-1e-6).mean(0)
                tag=f'preview{H}'
                meta[tag]={k:p.n for k,p in ctrl.plans.items()}
                row=dict(case=case,mode='limited',method=tag,seed=seed,setup_s=setup,simulation_s=perf_counter()-start,
                     kkt=max(v.worst for v in ctrl.plans.values()),negative=sum(v.neg for v in ctrl.plans.values()),
                     evals=sum(v.checked for v in ctrl.plans.values()))
                row.update({k:float(v.mean()) for k,v in data.items() if v.ndim==1})
                ctrl.audit=False
                tm=[]
                for i in range(-2,args.bench):
                    for k in range(N):
                        x=test[k,max(i,0):max(i,0)+1]
                        pre=perf_counter_ns()
                        ctrl(k,x)
                        if i>=0:
                            tm.append((perf_counter_ns()-pre)/1000)
                row.update(p50_us=float(np.median(tm)),p95_us=float(np.percentile(tm,95)))
                np.savez_compressed(folder/f'limited_{tag}_{seed}.npz',**{k:v for k,v in data.items() if v.ndim==1},
                                    lat_us=tm,act=data['actions'][:,:64])
                logs.append(row)
                print(case,H,seed,row['cost'],row['hit'],row['kkt'],flush=True)
        meta['total_s']=perf_counter()-tic
        write_json(folder/'metrics.json',logs)
        write_json(folder/'meta.json',meta)
