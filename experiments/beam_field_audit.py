"""Raw four-channel prefix replay, reflection, clamping and experiment-five equivalence."""
import numpy as np
from beam_field import dump,load,NT,MID,GRID,ANCHOR,TIMES,NG
from beam_field_model import Field,Moving,projection,features,geometry,static
from beam_moving_fit import PAR


def compiled(m,proj,i=ANCHOR):
    mean,ops,bias = proj
    op = ops[i]
    p = op.shape[1]
    J = np.empty((TIMES[i]+1,4,p+NG))
    B = np.zeros((16,p+NG))
    B[:,p:] = m.C.T
    for k in reversed(range(len(J))):
        W,gain = m.steps[k]
        O = gain @ B
        O[:,:p] += W @ op[4*k:4*k+4]
        J[k] = O
        B = m.b.F.T @ (B-m.H.T @ O)
    return J.reshape(len(op),-1),np.r_[bias[i]-mean[:len(op)] @ op,np.zeros(NG)]


def unpack(z):
    u = z[:,:65].reshape(-1,13,5)
    return geometry(u),z[:,65:65+NG]+z[:,65+NG:],u[:,-1]


def run(args):
    m = Field()
    proj = projection(args.data)
    a = {}
    def check(key,err,tol=1e-8):
        v = float(np.abs(err).max())
        a[key] = max(a.get(key,0.),v)
        assert v<=tol,(key,v)
    seed = 27432
    w,h,y,r = m.simulate(64,seed,0,prior=True,keep=64)
    signal,true,_ = Moving().batch(64,np.random.default_rng([seed,0,1]))
    check("prior_whitened_rel", (signal-w[:,:2004])/(1+abs(signal)),2e-7)
    check("e5_history",true[:,:65]-h[:,:13].reshape(64,65))
    check("e5_midpoint_mm",true[:,-1]-y[:,ANCHOR,MID],1e-7)
    s,p = np.split(r["loads"].reshape(-1,6),2,1)
    lift = static(GRID,s,p)
    check("mirror_mm",static(GRID,-s,p)-lift[:,::-1])
    check("clamp_mm",lift[:,[0,-1]])
    check("mode_slope",m.b.phi(GRID[[0,-1]],1))
    from beam_filter import equilibrium
    check("equilibrium_mid_mm",lift[:,MID]-[equilibrium(list(zip(1+.75*u,72*f)))[5] for u,f in zip(s,p)])
    d = load(args.confirm/"confirm.npz",["y","geom","lin","mom"])
    r = load(args.confirm/"confirm_replay.npz")
    raw = r["obs"][:64]
    check("boundary_truth",d["y"][:,:,[0,-1]])
    check("boundary_lin",d["lin"][:,:,[0,-1]])
    w,_ = m.whiten(raw)
    alt = raw.copy()
    alt[:,501:] = np.random.default_rng(seed).normal(size=alt[:,501:].shape)
    other,_ = m.whiten(alt)
    for key,arr in features(other,*proj,[ANCHOR]).items():
        check("future_replacement_"+key,arr[:,0]-d[key][:64,ANCHOR])
    for i,t in enumerate(TIMES):
        J,b = compiled(m,proj,i)
        assert len(J)==4*(t+1)
        obs = raw[:,:t+1]
        g,z,mom = unpack(obs.reshape(64,-1) @ J+b)
        rev,rz,_ = unpack((obs*[1,1,-1,-1]).reshape(64,-1) @ J+b)
        check("raw_projection_geom",g-d["geom"][:64,i])
        check("raw_projection_mm",z-d["lin"][:64,i]-r["common"][:64,i])
        check("raw_projection_mom",mom-d["mom"][:64,i])
        check("reflection_geom",rev-g*PAR)
        check("reflection_shape",rz-z[:,::-1])
    dump(args.out/"checks.json",dict(seed=seed,paths=len(raw),times=NT,max_abs=a))
    print(a)

