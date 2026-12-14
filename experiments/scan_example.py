"""Two-strip deterministic grid example chosen for teaching, not a method comparison."""
import argparse,itertools,json,platform,sys,time
from pathlib import Path
import numpy as np, scipy, torch
from scipy.signal import fftconvolve
from scan import s

STEPS=np.array(list(itertools.product(s.ACTIONS,repeat=2)))
X=np.array([.4,1.4])

def values(dx):
    size=round(16/dx)
    c=np.arange(-size,size+1)*dx
    y=c[:,None]
    pos=np.rint((X+STEPS)/dx).astype(int)+size
    sd=np.sqrt(s.H)
    first=s.plus(y-s.M/2,sd)+s.plus(-y.T-s.M/2,sd)+s.plus(y.T-y-s.M,sd*np.sqrt(2))
    p=np.exp(-.5*(c/sd)**2)
    p/=p.sum()
    p=p[np.abs(c)<7]
    shift=round(s.STEP/dx)
    v=np.zeros_like(first)
    out=[]
    for k in range(s.N):
        q=first+fftconvolve(fftconvolve(v,p[:,None],mode="same"),p[None,:],mode="same")
        out.append((s.DS*q[pos[:,0],pos[:,1]]).tolist())
        v=q
        for axis in [0,1]:
            padded=np.pad(v,((shift,shift),(0,0)) if axis==0 else ((0,0),(shift,shift)),mode="edge")
            v=np.minimum.reduce([v,np.take(padded,np.arange(len(c)),axis=axis),
                                 np.take(padded,2*shift+np.arange(len(c)),axis=axis)])
    return out

def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    a=parser.parse_args(argv)
    path=a.out/"two_strip.json"
    if path.exists():raise FileExistsError(path)
    start=time.perf_counter()
    record=dict(x=X.tolist(),moves=STEPS.tolist(),python=platform.python_version(),numpy=np.__version__,
                scipy=scipy.__version__,torch=torch.__version__,device="cpu",seed=None,
                command="python "+" ".join(sys.argv),area_by_k={})
    for dx in [.05,.025]:
        out=values(dx)
        assert np.argmin(out[0])==3 and np.argmin(out[-1])==0
        record["area_by_k"][dx]=out
        print(dx,np.array(out)[:,[3,0]],flush=True)
    record["elapsed"]=time.perf_counter()-start
    a.out.mkdir(exist_ok=True,parents=True)
    with path.open("x",encoding="utf8") as f:json.dump(record,f,indent=2)
