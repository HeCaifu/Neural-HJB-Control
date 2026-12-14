"""Three pre-derived models. CLI via compare.py --three."""
from beam_stage1 import write_json, limits
from beam_modes import ModalBeam, verify
import argparse, hashlib, json, sys, platform, subprocess, time, csv
from pathlib import Path
from functools import lru_cache
import numpy as np
import scipy
from scipy.linalg import expm
from scipy.special import ndtr
import torch

torch.set_num_threads(1)
DT=.15
PROFILES=[('A',16),('A',12),('B',15)]
def clear(r,s):
    return limits(s) if r=='A' else limits(s)[[2,3,0,1]]


def route(d,index,wait=0):
    b=ModalBeam(d)
    label,n=PROFILES[index]
    b.N=n+wait
    b.weights=np.full(b.N+1,b.h)
    b.weights[[0,-1]]*=.5
    b.edges=np.array([np.full(4,.24) if j<wait else clear(label,2.4*(j-wait)/n)
                     for j in range(b.N+1)])
    b.fine=np.array([np.hstack([clear(label,2.4*(k+(j+1)/8)/n) for j in range(8)]) for k in range(n)])
    if wait:
        b.fine=np.vstack((np.full((wait,32),.24),b.fine))
    b.K,b.P,b.offset=[],[b.G+.5*b.h*b.Q],[0.]
    for k in reversed(range(b.N)):
        P=b.P[0]
        K=b.D@P@b.F/(b.h*.12+b.D@P@b.D)
        b.K.insert(0,K)
        b.P.insert(0,b.weights[k]*b.Q+b.F.T@P@(b.F-np.outer(b.D,K)))
    return b

# Tray, SI units
G=9.81
A0=.9
JOLT=.252
H=.10
MOVE=8
STEPS=MOVE+2
GOAL=18
@lru_cache(None)
def moves(t,l,j):
    if t==MOVE:
        return (0,) if (l,j)==(GOAL,0) else ()
    if t>MOVE:
        return (0,)
    return tuple(a for a in [-1,0,1] if 0<=j+a<=2 and l+2*j+a<=GOAL
                 and moves(t+1,l+2*j+a,j+a))


def cups(L,h,zeta,dt=H/4):
    # Analytic damped oscillator with a constant input, last axis holds per-cup data.
    om2=G*np.pi/L*np.tanh(np.pi*h/L)
    r=zeta*np.sqrt(om2)
    w=np.sqrt(om2-r*r)
    s,c=np.sin(w*dt)/w,np.cos(w*dt)
    p=np.exp(-r*dt)
    return p*(c+r*s),p*s,-p*om2*s,p*(c-r*s),4*L/(np.pi**2*G)


# Deck, seconds, metres and m/s
KAP=.75
SW=.60
SP=.065
DELTA=.5
U=np.array([-.8,-.4,0.,.4,.8])
E=.27
W=.36
BUDGET=9
def deck(dt=DELTA):
    k=KAP
    r=np.exp(-k*dt)
    b=(1-r)/k
    d=(1-r*r)/(2*k)
    F=np.array([[1.,-b],[0.,r]])
    S=SW**2*np.array([[(dt-2*b+d)/k**2,-(b-d)/k],[-(b-d)/k,d]])
    S[0,0]+=SP**2*dt
    return F,np.array([dt,0.]),S


def save(file,rows):
    with file.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def checks():
    verify()
    for i,(r,n) in enumerate(PROFILES):
        b=route(8,i)
        np.testing.assert_allclose(b.fine[:,-4:],b.edges[1:],atol=1e-12)
        assert abs(b.mix.sum())<1e-12 and abs(b.mix@np.arange(4))<1e-12
        assert b.N+1<=18 and b.N==round((2.4 if r=='A' else 3)/(DT*(1 if n==16 else 4/3)))
        if i==0: np.testing.assert_allclose(b.edges,ModalBeam(8).edges)
    assert 3/(DT*1)>18
    # Assemble schedules twice, without sharing the pruning logic.
    import itertools
    brute=set()
    for a in itertools.product([-1,0,1],repeat=MOVE):
        v=np.cumsum(a)
        if min(v)>=0 and max(v)<=2 and v[-1]==0 and 2*sum(v)==GOAL:brute.add(a)
    def grow(t,l,j):
        if t==MOVE:return [()]
        return [(a,)+tail for a in moves(t,l,j) for tail in grow(t+1,l+2*j+a,j+a)]
    assert brute==set(grow(0,0,0)) and len(brute)>1
    for L,h,z in [(.095,.055,.04),(.14,.08,.06)]:
        a,b,c,d,gain=cups(L,h,z)
        o=G*np.pi/L*np.tanh(np.pi*h/L)
        exact=expm(H/4*np.array([[0,1,0],[-o,-2*z*np.sqrt(o),-gain*o],[0,0,0]]))
        np.testing.assert_allclose([[a,b,(a-1)*gain],[c,d,c*gain]],exact[:2],atol=1e-12)
        np.testing.assert_allclose(a*(-gain)+(a-1)*gain,-gain)
    F,D,S=deck()
    A=np.array([[0.,-1.],[0.,-KAP]])
    V=np.diag([SP**2,SW**2])
    M=expm(DELTA*np.block([[A,V],[np.zeros((2,2)),-A.T]]))
    np.testing.assert_allclose(M[:2,:2],F)
    np.testing.assert_allclose(M[:2,2:]@F.T,S,atol=1e-12)
    F2,D2,S2=deck(2*DELTA)
    np.testing.assert_allclose(F@F,F2)
    np.testing.assert_allclose(F@S@F.T+S,S2)
    assert S[0,1]<0 and np.linalg.eigvalsh(S).min()>0
    for cont,jump in [(1.,.4),(.3,.6),(.4,.4)]:
        v=min(cont,jump)
        assert min(cont-v,jump-v)==0 and max(cont-v,jump-v)>=0
    return dict(beam='profile, moments and 32 modes passed',cup_schedules=len(brute),
                tray='exact terminal, signs and expm passed',deck='Van Loan, delay and sign passed')


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['check','beam','tray','deck','beammpc','report','trayfit','deckfit','cross','effort'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--paths',type=int,default=4096)
    p.add_argument('--seed',type=int,default=113)
    p.add_argument('--test',type=int,default=630177)
    p.add_argument('--train',type=int,default=0)
    p.add_argument('--confirm-price',action='store_true')
    p.add_argument('--cpu',type=Path)
    p.add_argument('--gpu',type=Path)
    a=p.parse_args(argv)
    tests=checks()
    a.out.mkdir(parents=True,exist_ok=False)
    tic=time.perf_counter()
    meta=dict(command=subprocess.list2cmdline([sys.executable,*sys.argv]),cpu=platform.processor(),
        python=sys.version,system=platform.platform(),torch=torch.__version__,numpy=np.__version__,
        scipy=scipy.__version__,checks=tests,seed=a.seed,test=a.test,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')
                 if p.name.startswith(('three_','beam_','lift_hybrid','compare'))})
    write_json(a.out/'meta.json',meta)
    print(tests,flush=True)
    if a.task!='check':
        from importlib import import_module
        m=import_module('three_'+('beam' if a.task=='beammpc' else a.task))
        m.run(a)
    meta['elapsed_s']=time.perf_counter()-tic
    write_json(a.out/'meta.json',meta)
