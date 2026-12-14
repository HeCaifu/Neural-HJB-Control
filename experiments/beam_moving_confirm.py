"""Frozen confirmatory evaluation. Raw 1 kHz readout with independent noise before whitening."""
from beam_moving import arrays,dump,table
from beam_moving_model import Moving,RATES,K,ROT,M,moments,SD,geometry
from beam_moving_audit import compiled
from beam_moving_report import selection,loader,summary,pairs,apply_all
import numpy as np


def direct(m,n,seed,i):
    noise = np.random.default_rng([seed,i,1])
    rng = np.random.default_rng([seed,i,2])
    b = m.b
    a,c = m.tf,m.L
    g,v = rng.normal(size=(2,n,7))
    state = noise.normal(size=(n,2*M))
    prev = np.zeros((n,M))
    obs = np.empty((n,K,4))
    for k,ramp in enumerate(m.ramps):
        if k:
            ng,nv = rng.normal(size=(2,n,7))
            g,v = (g*a[:,0,0]+v*a[:,0,1]+ng*c[:,0,0],
                   g*a[:,1,0]+v*a[:,1,1]+ng*c[:,1,0]+nv*c[:,1,1])
        s,p = moments(g)
        load = m.load(s,p*ramp)
        modal = load[:,5:]
        if k:
            state = (state @ b.F.T-(modal-prev) @ m.J.T+
                     noise.normal(size=state.shape) @ b.chol.T)
        prev = modal
        raw = load[:,:4] @ ROT + state @ b.H[:4].T+noise.normal(size=(n,4))*SD[:4]
        obs[:,k] = raw @ ROT.T
    return obs,load[:,4]+state @ b.C


def run(args):
    fit = arrays(args.data/"calibration.npz")
    op,off = compiled(Moving(),fit)
    chosen = selection(args)
    frozen = {k for grp in chosen.values() for k in grp.values()}
    frozen.update(["kf","mixture","nn_32768_recent","nn_32768_history","nn_32768_now",
                   "poly_32768_history","poly_32768_now"])
    models = loader(args,fit,frozen)
    # Only nominal paths are used for confirmation. Slow and fast reuse random streams.
    plan = [("confirm",1.,16384,27371),("slow",.5,4096,27372),
            ("base",1.,4096,27372),("fast",1.5,4096,27372)]
    dump(args.out/"settings.json",dict(frozen=sorted(frozen),selected=chosen,plan=plan,block=512,
         multiplicity=["poly_32768_recent","decay_32768","mixture","kf"]))
    stats,byseed,paired = [],[],[]
    for name,rate,n,seed in plan:
        m = Moving(RATES*rate)
        preds = {key:[] for key in models}
        target = []
        for i in range(0,n,512):
            obs,y = direct(m,512,seed,i)
            z = obs.reshape(512,-1) @ op+off
            mom = z[:,:65].reshape(512,13,5)
            data = dict(mom=mom,lin=z[:,65],geom=geometry(mom),pc=z[:,66:-1])
            p = apply_all(data,models)
            for key in p:
                preds[key].append(p[key]+z[:,None,-1].T)
            target.append(y)
        pred = {k:np.column_stack(v) for k,v in preds.items()}
        truth = np.concatenate(target)
        np.savez_compressed(args.out/(name+".npz"),truth=truth,**pred)
        rows,seedrows,loss = summary(name,truth,pred)
        compare = pairs(name,loss,chosen)
        stats.extend(rows)
        byseed.extend(seedrows)
        paired.extend(compare)
        print(name,[(r["method"],round(float(r["rmse"]),6)) for r in rows],flush=True)
        table(args.out/"summary.csv",stats)
        table(args.out/"seeds.csv",byseed)
        table(args.out/"paired.csv",paired)

