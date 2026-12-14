"""Exploratory mesh check. Labels use known simulation modes, predictions use clamped splines only."""
import numpy as np
from scipy.interpolate import CubicSpline
from beam_field import dump,load,table,NT,NG,GRID,TIMES,MID,WT,ANCHOR,SEEDS
from beam_field_fit import infer_nn,infer_poly
from beam_field_score import selection,batched,SCOPES
from beam_field_classic import gm
from beam_field_model import Field,static


def truth_dense(m,grid,truth,loads):
    s,p = np.split(loads.reshape(-1,6),2,axis=1)
    # Remove the exact static term. The remainder is a known eight-mode vibration.
    # Solve for physical amplitudes, without including tau in the basis conditioning.
    phi = m.b.phi(GRID)
    c = truth.reshape(-1,NG)-static(GRID,s,p)
    amp = np.linalg.lstsq(phi,c.T,rcond=None)[0].T
    assert abs(amp @ phi.T-c).max()<1e-9
    z = static(grid,s,p)+amp @ m.b.phi(grid).T
    z = z.reshape(*truth.shape[:2],-1)
    err = float(abs(z[:,:,::10]-truth).max())
    assert err<1.e-9
    return z,err


def run(args):
    import torch
    torch.set_num_threads(1)
    r = load(args.confirm/"confirm_replay.npz")
    n = len(r["obs"])
    d = {k:a[:n].copy() for k,a in load(args.confirm/"confirm.npz").items()}
    grid = np.linspace(GRID[0],GRID[-1],10*(NG-1)+1)
    truth = d["y"]+r["common"]
    z,err = truth_dense(Field(),grid,truth,r["loads"])
    # Linear interpolation operator for the clamped piecewise cubic, fixed slopes = 0.
    spline = CubicSpline(GRID,np.eye(NG),bc_type="clamped")
    U = spline(grid).T
    np.testing.assert_allclose(U[:,::10],np.eye(NG),atol=1.e-12)
    np.testing.assert_allclose(spline(GRID[[0,-1]],1),0.,atol=1.e-12)
    oracle = abs(truth @ U-z)
    w = np.ones(len(grid))/(len(grid)-1)
    w[[0,-1]] *= .5
    dump(args.out/"audit.json",dict(n=n,times=NT,grid=len(grid),node_mismatch_mm=err,
         interpolation_true_max_um=1000*oracle.max(),interpolation_true_rmse_um=1000*np.sqrt((oracle**2 @ w).mean())))
    base = d["lin"]+r["common"]
    mix = base.copy()
    for i in range(NT):
        mix[:,i] += gm(d["mom"][:,i],load(args.mixture/f"gm_{i}.npz"))
    heads = dict(linear=[base],gm=[mix])
    for method,pred in load(args.ensemble/"ensemble.npz").items():
        heads[method] = [pred+r["common"]]
    for name,src,ids in (("poly_best",args.poly,[None]),("gru_best",args.nn,SEEDS)):
        heads[name] = []
        num = selection(src)["field"]["best"]
        for seed in ids:
            fn = infer_poly(src/"models","field",num) if seed is None else infer_nn(src/"models","field",num,seed)
            u = base.copy()
            u[:,:,1:-1] += batched(fn,d["geom"],512)
            heads[name].append(u)
    rows = []
    for name,outputs in heads.items():
        scores = []
        for out in outputs:
            node = out-truth
            dense = out @ U-z
            one = []
            for scope,index in zip(SCOPES,([ANCHOR],slice(None))):
                a,b = node[:,index,:],dense[:,index,:]
                one.append([(a**2 @ WT).mean(),(b**2 @ w).mean(),
                            np.quantile(abs(a).max((1,2)),.95),np.quantile(abs(b).max((1,2)),.95)])
            scores.append(one)
        for scope,(a,b,p,q) in zip(SCOPES,np.mean(scores,axis=0)):
            rows.append(dict(method=name,scope=scope,node_rmse=np.sqrt(a),dense_rmse=np.sqrt(b),
                       rmse_delta_um=1000*(np.sqrt(b)-np.sqrt(a)),node_p95=p,dense_p95=q,peak_delta_um=1000*(q-p)))
    table(args.out/"mesh.csv",rows)
    print("Dense comparison complete",n)

