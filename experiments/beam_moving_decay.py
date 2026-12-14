"""Exploratory lag-dependent ridge regularization on the entire 13-time history."""
from beam_moving import arrays,SIZES
from beam_moving_fit import basis,coords,structure
from beam_filter import table
from time import perf_counter
import numpy as np


def run(args):
    data = [arrays(args.data/(k+".npz")) for k in ("train","valid","test","fresh")]
    rows = []
    result = [{},{}]
    for n in SIZES:
        start = perf_counter()
        g = [coords(d,"history",None)[0] for d in data]
        g[0] = g[0][:n]
        sign = coords(data[1],"history",None)[1]
        mu = g[0].mean(0)*(sign>0)
        sd = g[0].std(0)
        terms = structure("history",sign)
        Y,V = [(d["y"]-d["lin"])[:n] for d in data[:2]]
        A,W = [basis((x-mu)/sd,terms) for x in g[:2]]
        centre = A.mean(0)
        scale = A.std(0).clip(1e-9)
        A -= centre
        A /= scale
        W -= centre
        W /= scale
        G,rhs = A.T @ A,A.T @ (Y-Y.mean())
        del A
        valid = float("inf")
        log = []
        for horizon in (1,2,4,8):
            # Prior standard deviation halves every horizon*25 ms, after the first lag.
            w = np.array([2.**(-max(0,max(js)//6-1)/horizon) for degree,js in terms])
            e,u = np.linalg.eigh(G*np.outer(w,w))
            alpha = np.array([.0001,.01,.1,1.,10.,100.,1000.])
            beta = w[:,None]*(u @ ((u.T @ (rhs*w))[:,None]/(e.clip(0)[:,None]+alpha)))
            mse = ((W @ beta+(Y.mean()-V)[:,None])**2).mean(0)
            for j,val in enumerate(mse):
                row = dict(n=n,horizon=horizon,alpha=alpha[j],valid=val,params=len(w)+1)
                log.append(row)
                if val<valid:
                    valid,coeff,record = val,beta[:,j]/scale,row.copy()
        idx = np.full((len(terms),5),len(sign),np.int32)
        for i,(k,js) in enumerate(terms):
            idx[i,:k] = js
        bias = Y.mean()-centre @ coeff
        record["seconds"] = perf_counter()-start
        print(record,flush=True)
        rows.append(record)
        table(args.out/f"candidates_{n}.csv",log)
        np.savez_compressed(args.out/f"decay_{n}.npz",idx=idx,mu=mu,sd=sd,coef=coeff,bias=bias)
        for i,x in enumerate(g[2:]):
            result[i][f"decay_{n}"] = data[2+i]["lin"]+basis((x-mu)/sd,terms) @ coeff+bias
    for i,key in enumerate(("test","fresh")):
        np.savez_compressed(args.out/(key+".npz"),**result[i])
    table(args.out/"selection.csv",rows)

