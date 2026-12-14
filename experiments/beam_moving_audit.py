"""Step refinement at identical observation times and independent, uncompressed raw replay."""
import numpy as np
from beam_moving import arrays, dump, table
from beam_filter import equilibrium
from beam_moving_model import Moving,observables,ROT,K,SD,SPLITS,HIST_SIGN
from beam_filter_dynamic import SCORE,M


def replay(m,path):
    n = path.shape[1]
    b = m.b
    state = np.zeros((n,2*M))
    prev = np.zeros((n,M))
    obs = []
    for j,row in enumerate(path):
        z = m.load(row[:,:3],row[:,3:])
        if j:
            state = state @ m.F.T-(z[:,5:]-prev) @ m.J.T
        if j%m.sub==0:
            obs.append(z[:,:4]+state @ m.H.T)
        prev = z[:,5:]
    return np.stack(obs,1),z[:,4]+state @ b.C


def compiled(m,fit):
    # Adjoint of chronological whitening with a final common-state readout.
    op = np.column_stack((fit["B"],fit["T"][:,:32]))
    J = np.empty((K,4,op.shape[1]+1))
    B = np.zeros((2*M,op.shape[1]+1))
    B[:,-1] = m.b.C
    for k in reversed(range(K)):
        W,gain = m.steps[k]
        O = gain @ B
        O[:,:-1] += W @ op[4*k:4*k+4]
        J[k] = O
        B = m.b.F.T @ (B-m.H.T @ O)
    offset = np.r_[fit["outmean"],np.zeros(32),0.]
    offset[:-1] -= fit["mean"] @ op
    return J.reshape(4*K,-1),offset


def run(args):
    m = Moving()
    fit = arrays(args.data/"calibration.npz")
    out = args.out
    model2,model4 = Moving(substeps=2),Moving(substeps=4)
    raw = []
    checks = []
    audit = dict(refinement_seed=27318,physical_seed=27315,noise_seed=27316)
    x = np.linspace(-1,1,51)
    p = np.zeros((51,3))
    p[:,0] = 1.
    z = m.load(np.repeat(x[:,None],3,axis=1),p)
    e = np.stack([equilibrium([(1+.75*s,72)]) for s in x])
    audit["contact_table_error"] = float(max(abs(z[:,:4]-e[:,:4] @ ROT.T).max(),abs(z[:,4]-e[:,5]).max()))
    for i in range(8):
        _,_,path = model4.batch(32,np.random.default_rng([27318,i]),True)
        outputs = [replay(model,path[::4//model.sub]) for model in (m,model2,model4)]
        subset = {}
        for j,(obs,target) in enumerate(outputs):
            u,common = m.whiten(obs)
            subset["w"+str(j)] = u
            subset["z"+str(j)] = target-common
            subset["true"+str(j)] = target
        checks.append(subset)
    merged = {k:np.concatenate([b[k] for b in checks]) for k in checks[0]}
    noise = np.random.default_rng(27319).normal(size=merged["w0"].shape)
    refinement = {}
    for j in range(3):
        d = observables(merged["w"+str(j)]+noise,fit)
        for k in ("geom","pc","lin"):
            refinement[k+str(j)] = d[k]
        refinement["y"+str(j)] = merged["z"+str(j)]
        refinement["true"+str(j)] = merged["true"+str(j)]
    np.savez_compressed(out/"refinement.npz",**refinement)
    for j in (0,1):
        audit[f"physical_sag_step_rms_{j}"] = float(np.mean((merged[f"true{j}"]-merged[f"true{j+1}"])**2)**.5)
    print(audit,flush=True)
    for i in range(32):
        W,H,path = m.batch(32,np.random.default_rng([27315,i]),True)
        obs,z = m.direct(path,[27316,i])
        u,common = m.whiten(obs)
        if i==0:
            yy,zz = replay(m,path)
            wc,cc = m.whiten(yy)
            audit["deterministic_signal_max"] = np.max(abs(wc-W))
            audit["deterministic_target_max"] = np.max(abs(zz-cc-H[:,-1]))
            assert audit["deterministic_signal_max"]<1e-4 and audit["deterministic_target_max"]<1e-9
            refl = path.copy()
            refl[:,:,:3] *= -1
            yy2,zz2 = replay(m,refl)
            audit["reflection_max"] = max(np.max(abs(yy2-yy*np.array([1,1,-1,-1]))),np.max(abs(zz-zz2)))
            np.savez_compressed(out/"example.npz",contact=path[:,0],obs=obs[0] @ ROT,z=z[0])
        raw.append(dict(obs=obs,z=z,w=u,common=common,s=path[200,:,:3],p=path[200,:,3:],
                        last_s=path[-1,:,:3],last_p=path[-1,:,3:],
                        innovation=u-W,noise=z-common-H[:,-1]))
    data = {k:np.concatenate([b[k] for b in raw]) for k in raw[0]}
    audit["displacement_rms_m"] = np.mean((.75*(data["last_s"]-data["s"]))**2)**.5
    audit["force_change_rms_N"] = np.mean((72*(data["last_p"]-data["p"]))**2)**.5
    audit["full_force_mean_N"] = 72*data["last_p"].sum(1).mean()
    audit["full_force_sd_N"] = 72*data["last_p"].sum(1).std()
    audit["whitened_noise_mse"] = np.mean(data["innovation"]**2)
    audit["score_noise_mse"] = np.mean(data["noise"]**2)
    audit["predicted_noise_variance"] = m.var
    op,offset = compiled(m,fit)
    packed = data["obs"].reshape(len(data["z"]),-1) @ op+offset
    d = observables(data["w"],fit)
    actual = np.column_stack((d["mom"].reshape(len(data["z"]),-1),d["lin"],d["pc"][:,:32],data["common"]))
    audit["adjoint_max"] = np.max(abs(packed-actual))
    assert audit["adjoint_max"]<1e-7
    assert audit["reflection_max"]<1e-6
    assert abs(audit["whitened_noise_mse"]-1)<.01
    np.savez_compressed(out/"raw.npz",obs=data["obs"],common=data["common"],truth=data["z"],
                        y=data["z"]-data["common"],**d)
    dump(out/"audit.json",audit)
    print(audit,flush=True)

