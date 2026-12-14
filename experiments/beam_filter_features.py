"""Experiment E2. Causal features of the Gaussian (M1) filter, in row convention."""
from beam_filter import SEEDS
from beam_filter_dynamic import Beam, prepare, simulate, BASIS, SD, M, LAST, SCORE, START, T
import numpy as np

CONTRAST = np.array([[1.,0,1],[-1,0,1],[0,1,-1],[0,-1,-1]])
SPLITS = ((27111,4096),(27112,1024),(27113,4096))
N, VAL, CAL, TEST = 4096, 4608, 5120, 9216


def schedule(b, means, view):
    """Whiten also the uncertainty from the three static Gaussian load states."""
    start, H, filt, _ = prepare(b, view, *means)
    R = np.diag(SD[:len(H)]**2)
    P = np.eye(2*M)
    gram = np.zeros((4,4))
    V = BASIS @ BASIS.T
    steps = []
    for y0,gain,loggain,_,offset,slope,_,_ in filt:
        L = np.linalg.cholesky(H @ P @ H.T+R)
        E = loggain.T @ L
        W = np.linalg.inv(np.linalg.cholesky(np.eye(len(H))+E.T @ V @ E)).T
        W1 = np.linalg.solve(L.T,W)
        W2 = V @ E @ W
        gram += E @ E.T
        V = BASIS @ np.linalg.solve(np.eye(3)+BASIS.T @ gram @ BASIS,BASIS.T)
        assert np.allclose(slope,V @ offset,rtol=1e-8,atol=1e-9)
        steps.append((y0,gain,loggain,offset.mean(),slope,W1,W2,V @ CONTRAST))
        J = np.eye(2*M)-gain.T @ H
        P = b.F @ (J @ P @ J.T + gain.T @ R @ gain) @ b.F.T+b.Q
        P = .5*(P+P.T)
    return start,H,steps


def update(b,H,step,state,dot,obs):
    y0,gain,loggain,offset,slope,W1,W2,proj = step
    e = obs-y0-state @ H.T
    white = e @ W1-dot @ W2
    state = state+e @ gain
    dot = dot+e @ loggain
    lin = state @ b.C+offset+dot @ slope
    return state @ b.F.T,dot,white,lin,dot @ proj


def extract(b,plan,y):
    start,H,steps = plan
    m = len(H)
    n = y.shape[1]
    state = np.zeros((n,2*M))
    dot = np.zeros((n,4))
    x = np.empty((n,len(steps),2*m+4),np.float32)
    for j,step in enumerate(steps):
        obs = y[start+j,:,:m]
        state,dot,w,lin,c = update(b,H,step,state,dot,obs)
        x[:,j,:m],x[:,j,m:2*m],x[:,j,2*m],x[:,j,-3:] = obs,w,lin,c
    return x


def dataset(kind,view,reference):
    b = Beam()
    means = b.templates(kind,8)
    plan = schedule(b,means,view)
    start,H,steps = plan
    s = SCORE-start
    m = len(H)
    X = np.empty((TEST,len(steps),2*m+4),np.float32)
    Y = np.empty((TEST,len(steps)),np.float32)
    pos = 0
    for seed,n in SPLITS:
        for first in range(0,n,256):
            labels = np.arange(256)%4
            y,z = simulate(b,means,kind,seed,labels,first//4)
            X[pos:pos+256] = extract(b,plan,y)
            Y[pos:pos+256] = z[start:].T
            if not pos:
                tmp = y[:,:8].copy()
                rng = np.random.default_rng(27118)
                tmp[:start] = rng.normal(size=tmp[:start].shape)
                tmp[SCORE+1:] = rng.normal(size=tmp[SCORE+1:].shape)
                if m==4:
                    tmp[:,:,4] = rng.normal(size=tmp[:,:,4].shape)
                alt = extract(b,plan,tmp)
                delta = abs(alt[:,:s+1]-X[:8,:s+1]).max()
                assert delta<1e-5, delta
            pos += 256
    with np.load(reference/"confirm"/(kind+"_paths.npz")) as ref:
        diff = max(abs(X[CAL:,s,2*m]-ref[view+"_linear"]).max(),
                   abs(Y[CAL:,s]-ref[view+"_y"]).max())
        assert diff<1e-5, diff
    return X,Y,plan,b,dict(perturb_max=float(delta),old_test_max=float(diff))


def commands(kind,start):
    t = T[start:]
    u = np.minimum(1,t/.2)
    ramp = u**3*(10-15*u+6*u*u) if kind=="R" else np.ones_like(u)
    acc = np.where(t>=.2,.8*np.sin(2*np.pi*(t-.2)/.8),0)
    return np.column_stack((t,ramp,acc)).astype(np.float32)


def m4_features(X,s,m):
    cols = [X[:,s,m:]]
    for window in (10,50,200):
        a = X[:,s+1-window:s+1,m:2*m+1]
        cols.extend((a.mean(1),a.std(1)))
    return np.column_stack(cols).astype(np.float64)

