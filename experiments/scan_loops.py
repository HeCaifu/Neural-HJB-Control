"""Paired replay of the four control diagrams using the frozen paper solver."""
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch
import scipy
from scan import s,stats
from scan_ablation import tabulate
from controllers import scan_feedback as cf

ROOT=Path(__file__).resolve().parents[1]
SAVED=ROOT/"results/windows_ryzen7h260_cpu/20261213_scan_d12_h05_v1"
SUB=8


def paths(seed,b):
    rng=np.random.default_rng(seed)
    return (rng.normal(0,s.SD0,(b,s.D)),
            rng.normal(0,np.sqrt(s.H/SUB),(s.N,SUB,b,s.D)))


def rollout(control,initial,noise):
    x=initial.copy()
    prev=x
    area=np.zeros(len(x))
    distance=np.zeros(len(x))
    endpoint=np.zeros(len(x))
    trace=[x[0].tolist()]
    commands=[]
    cumulative=[0.]
    peak=0.
    for j,dw in enumerate(noise):
        u=control(x,prev,s.N-j)
        assert u.shape==x.shape and np.isin(u,s.ACTIONS).all()
        prev=x.copy()
        commands.append(u[0].tolist())
        distance+=np.abs(u).sum(1)
        peak=max(peak,float(np.abs(x).max()),float(np.abs(np.diff(x,axis=1)).max()))
        for increment in dw:
            x+=increment+u/SUB
            loss=s.DS*s.geometric(x)
            area+=loss/SUB
            trace.append(x[0].tolist())
        endpoint+=loss
        cumulative.append(float(area.mean()))
    assert peak+4*s.STEP<24
    return dict(area=area,travel=distance,endpoint=endpoint,cumulative=cumulative,
                path=trace,actions=commands,largest_table_argument_bound=peak+4*s.STEP)


def tune():
    initial,noise=paths(76204,512)
    tests=[]
    for kp in [1,1.5,2,2.5,3,4,6,8]:
        for kd in [0,.02,.05,.1,.2,.4]:
            record=rollout(lambda x,p,k:cf.pd(x,p,kp,kd),initial,noise)
            tests.append((kp,kd,float(record["area"].mean())))
    return (min((t for t in tests if t[1]>0),key=lambda t:t[2]),
            min((t for t in tests if t[1]==0),key=lambda t:t[2]),tests)


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--paths",type=int,default=2048)
    parser.add_argument("--seed",type=int,default=63592)
    a=parser.parse_args(argv)
    if (a.out/"loops.json").exists():raise FileExistsError(a.out)
    torch.set_num_threads(1)
    t0=time.perf_counter()
    pd,p,tune_results=tune()
    tuning_s=time.perf_counter()-t0
    print("validation",pd,p,flush=True)
    t=time.perf_counter()
    config=s.plan_tables(2)
    single=s.tables()
    setup={"MPC":time.perf_counter()-t}
    frozen=json.loads((SAVED/"ablation_ridge1.0.json").read_text())["coefficients"]
    controllers={
        "PD":lambda x,prev,k:cf.pd(x,prev,*pd[:2]),
        "P":lambda x,prev,k:cf.pd(x,prev,*p[:2]),
        "MPC":lambda x,prev,k:cf.plan(x,config) if k>=2 else s.choose(x,single)[1],
    }
    audits={}
    for seed in [11,23,37]:
        t=time.perf_counter()
        net=s.load(SAVED/f"net{seed}.npz",s.N)
        setup[f"direct{seed}"]=time.perf_counter()-t
        t=time.perf_counter()
        tails=cf.tail_tables(net)
        setup[f"extra_hybrid{seed}"]=time.perf_counter()-t
        audits[seed]=cf.verify(net,tails,config)
        controllers[f"direct{seed}"]=lambda x,prev,k,n=net:s.choose(x,n[k])[1]
        controllers[f"hybrid{seed}"]=lambda x,prev,k,h=tails:cf.plan(x,config,h[k]) if k>=2 else s.choose(x,single)[1]
        if seed==11:
            controllers["gradient11"]=lambda x,prev,k,n=net:-np.sign(s.valgrad(x,n[k])[1])*s.STEP
            spl=[None,single]+[tabulate(torch.tensor(v,dtype=torch.double),s.D) for v in frozen[str(seed)]]
            controllers["spline11"]=lambda x,prev,k:s.choose(x,spl[k])[1]
    initial,noise=paths(a.seed,a.paths)
    rows={}
    distributions={}
    for key,controller in controllers.items():
        row=rollout(controller, initial,noise)
        distributions[key]=row["area"]
        for field in ("area","travel","endpoint"):
            row[field]=stats(row[field])
        rows[key]=row
        print(key,row["area"],row["travel"],flush=True)
    paired={f"{k}-{m}":stats(y-v) for k,y in distributions.items() for m,v in distributions.items() if k!=m}
    # Interleave warm and timed calls. The previous sample is available to every controller.
    rng=np.random.default_rng(54167)
    tm={k:[] for k in controllers}
    for j in range(352):
        pos=j%len(initial)
        x=initial[pos:pos+1]
        prev=x+noise[0,:,pos].sum(0)
        for key in rng.permutation(list(controllers)):
            controller=controllers[key]
            t=time.perf_counter_ns()
            controller(x,prev,s.N-j%s.N)
            if j>=32:tm[key].append((time.perf_counter_ns()-t)/1000)
    for key in rows:
        rows[key]["latency_us"]=np.percentile(tm[key],[50,95]).tolist()
    files=[Path(__file__),Path(cf.__file__),Path(s.__file__),ROOT/"experiments/scan_ablation.py",
           SAVED/"ablation_ridge1.0.json",*(SAVED/f"net{k}.npz" for k in (11,23,37))]
    data=dict(command="python "+" ".join(sys.argv),platform=platform.platform(),device="cpu",
              torch_threads=torch.get_num_threads(),torch=torch.__version__,scipy=scipy.__version__,
              python=platform.python_version(),numpy=np.__version__,seed=a.seed,paths=a.paths,
              noise=1.,substeps=SUB,period=s.H,periods=s.N,agents=s.D,spacing=s.PITCH,swath=s.WIDTH,
              forward_speed=s.SPEED,rate=s.RATE,initial_sd=s.SD0,validation_seed=76204,validation_n=512,
              pd=pd,p=p,validation=tune_results,tuning_s=tuning_s,checks=audits,control=rows,
              paired=paired,table_setup_s=setup,elapsed_s=time.perf_counter()-t0,
              sha256={f.resolve().relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"loops.json").open("x",encoding="utf8") as f:json.dump(data,f,ensure_ascii=False,indent=2)
    print("total s",data["elapsed_s"])
