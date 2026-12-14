"""Controllers return displacement during the next hold, in metres."""
import itertools
import numpy as np
from scipy.signal import fftconvolve
from solvers import scan_hjb as s


def pd(x, previous, kp, kd):
    """Zero reference, backward difference of sampled error. First difference is zero."""
    velocity = -kp*x - kd*(x-previous)/s.H
    return np.clip(np.rint(velocity/s.RATE), -1, 1)*s.STEP


def expectation(table, std):
    """Integrate a local continuation against the first innovation, constant outer extension."""
    dx = s.TABLE[1]-s.TABLE[0]
    m = int(np.ceil(8*std/dx))
    weights = np.exp(-.5*(np.arange(-m,m+1)*dx/std)**2)
    return fftconvolve(np.pad(table,m,mode="edge"), weights/weights.sum(), mode="valid")


def tail_tables(net):
    """At k>=3 there are k-2 periods after the 2-step planning window.
    H_(k-1) = Q_(k-1) - C already integrates the SECOND innovation.
    Average over the FIRST only. k=1,2 have no remaining terminal cost.
    """
    result = [None, None, None]
    for k in range(3, s.N+1):
        tail = tuple(expectation(net[k-1][j]-net[1][j], np.sqrt(s.H*(2 if j==0 else 1)))
                     for j in range(3))
        result.append(tail)
    return result


def plan(x,config,tail=None,return_score=False):
    """Two-step open-loop stochastic MPC, with optional expected terminal cost.
    The same chain optimizer and stage tables are used with and without the tail.
    """
    seq,cumulative,tabs = config
    z1 = x[:,:,None]+cumulative[:,0]
    z2 = x[:,:,None]+cumulative[:,1]
    def terms(z, e, p):
        edge = s.interp(np.stack((z[:,0],-z[:,-1]),1),e)
        pair = s.interp(z[:,1:,None,:]-z[:,:-1,:,None],p)
        return edge,pair
    e1,p1 = terms(z1,*tabs[0])
    e2,p2 = terms(z2,*tabs[1])
    node = None
    if tail is not None:
        p,e,a = tail
        te,tp = terms(z2,e,p)
        e2+=te
        p2+=tp
        node=s.interp(z2,a)
    score,action=s.solve(x,seq[:,0],e1+e2,p1+p2,node)
    return (score,action) if return_score else action


def verify(net, tails, config):
    """Check against independent action enumeration, original MPC and convolution identity."""
    rng=np.random.default_rng(41004)
    x=rng.normal(size=(19,3))
    assert np.array_equal(s.mpc(x,config), plan(x,config))
    assert np.array_equal(plan(x,config,tails[2]),plan(x,config))
    assert np.array_equal(pd(x,x,2,0),np.clip(np.rint(-x/s.STEP),-1,1)*s.STEP)
    seq=np.array(list(itertools.product(s.ACTIONS,repeat=6))).reshape(-1,2,3)
    z=x[:,None,None,:]+seq.cumsum(axis=1)
    m=s.gap(z)-np.array([s.M/2,s.M,s.M,s.M/2])
    dev=np.sqrt(s.H*np.arange(1,3)[:,None]*np.array([1,2,2,1]))
    cost=s.plus(m,dev).sum((2,3))
    p,e,a=tails[s.N]
    y=z[:,:,1]
    cost+=s.interp(y[:,:,0],e)+s.interp(-y[:,:,-1],e)
    cost+=s.interp(np.diff(y,axis=-1),p).sum(-1)+s.interp(y,a).sum(-1)
    score,u=plan(x,config,tails[s.N],True)
    allowed=(u[:,None,:]==seq[None,:,0]).all(2)
    regret=(np.where(allowed,cost,np.inf).min(1)-cost.min(1)).max()
    err=np.abs(score-cost.min(1)).max()
    assert regret<1e-5 and err<1e-5
    # Convolution of the analytical first-period hinge should give the 2-period hinge.
    identity=[]
    for j in (0,1):
        con=expectation(net[1][j],np.sqrt(s.H*(2 if j==0 else 1)))
        ref=config[2][1][1-j]
        identity.append(float(np.max(abs((con-ref)[14000:-14000]))))
    assert max(identity)<1e-8
    return dict(three_agent_regret=float(regret),score_error=float(err),gaussian_errors=identity,
                original_mpc_match=True,horizon_end_match=True)
