"""Serial ensemble square-root filter on the nonlinear moving contacts.
The independent Gaussian vibration is integrated analytically by whitening.
"""
import numpy as np
import torch
from time import perf_counter
from beam_moving import arrays
from beam_filter import dump,table
from beam_moving_model import SIG,K,SPLITS


@torch.no_grad()
def ensemble(m,obs,N,device,seed,rvar=1.,clip=None):
    torch.manual_seed(seed)
    def tensor(z):
        return torch.as_tensor(z,dtype=torch.float32,device=device)
    tf,L = tensor(m.tf),tensor(m.L)
    F,J,C,H = tensor(m.F.T),tensor(m.J.T),tensor(m.b.C),tensor(m.H.T)
    weights = tensor(np.stack([x[0] for x in m.steps]))
    gains = tensor(np.stack([x[1] for x in m.steps]))
    table = tensor(m.signal)
    readings = tensor(obs.reshape(len(obs),K,4))
    ramps = tensor(m.ramps)
    pred = []
    diagnostics = []
    for block in readings.split(max(1,65536//N)):
        B = len(block)
        g,v = torch.randn((2,B,N,7),device=device)
        # Sort initial contacts once to avoid an exchangeable ensemble mean.
        idx = torch.argsort(g[:,:,:3],dim=-1)
        idx = torch.cat((idx,idx+3,torch.full_like(idx[:,:,:1],6)),dim=-1)
        g,v = g.gather(2,idx),v.gather(2,idx)
        state = torch.zeros((B,N,16),device=device)
        maximum = torch.zeros((),device=device)
        for k in range(K):
            if k:
                ng,nv = torch.randn((2,B,N,7),device=device)
                g,v = (g*tf[:,0,0]+v*tf[:,0,1]+ng*L[:,0,0],
                       g*tf[:,1,0]+v*tf[:,1,1]+ng*L[:,1,0]+nv*L[:,1,1])
            maximum = torch.maximum(maximum,g.abs().amax())
            s = torch.erf(g[:,:,:3]*.7071067811865476)
            p = -torch.log((.5*torch.erfc(g[:,:,3:6]*.7071067811865476)).clamp_min(1e-30))
            p = p/p.sum(-1,keepdim=True).clamp_min(1e-12)*torch.exp(SIG*g[:,:,6:]-.5*SIG**2)*ramps[k]
            ix = (s+1)*(m.size/2)
            i = ix.long().clamp_max(m.size-1)
            q = (ix-i)*p
            load = (table[i]*(p-q).unsqueeze(-1)+table[i+1]*q.unsqueeze(-1)).sum(2)
            z = load[:,:,5:] @ J
            state = state-z
            diff = load[:,:,:4]+state @ H
            meas = diff @ weights[k]
            state = state-diff @ gains[k]
            signals = state @ F+z if k+1<K else (state @ C+load[:,:,4])[:,:,None]
            joint = torch.cat((g,v,signals,meas),dim=-1)
            # Deterministic serial square-root update. Four independent unit-noise channels.
            for j in range(4):
                y = joint[:,:,j-4]
                mean = y.mean(1,keepdim=True)
                a = y-mean
                inv = 1/(rvar+a.square().sum(1,keepdim=True)/(N-1))
                gain = (a[:,None,:] @ joint)*(inv/(N-1))[:,None,:]
                update = block[:,k,j:j+1]-mean-a/(1+torch.sqrt(rvar*inv))
                joint = joint+update.unsqueeze(-1)*gain
            g,v,state = joint[:,:,:7],joint[:,:,7:14],joint[:,:,14:-4]
            if clip is not None:
                g,v = g.clamp(-clip,clip),v.clamp(-clip,clip)
        pred.append(state[:,:,0].mean(1).cpu().numpy())
        diagnostics.append(float(maximum))
    return np.concatenate(pred),max(diagnostics)


def run_ensemble(args,m,fit):
    torch.set_num_threads(1)
    sig = arrays(args.data/"signals.npz")["w"]
    obs = sig+np.random.default_rng(SPLITS["test"][0]+10000).normal(size=sig.shape)
    truth = arrays(args.data/"test.npz")["y"][:len(obs)]
    out = {}
    stats = []
    for N in (64,256,1024):
        tic = perf_counter()
        seed = 27340+N
        value,limit = ensemble(m,obs,N,args.device,seed)
        assert np.isfinite(value).all(),N
        row = dict(size=N,seed=seed,queries=len(obs),rmse=np.sqrt(np.mean((value-truth)**2)),
                   mae=np.mean(abs(value-truth)),p95=np.quantile(abs(value-truth),.95),
                   max_latent=limit,seconds=perf_counter()-tic)
        print(row,flush=True)
        out["ens_"+str(N)] = value
        stats.append(row)
        table(args.out/"summary.csv",stats)
        np.savez_compressed(args.out/"predictions.npz",**out)


def robust(args):
    from beam_moving_model import Moving
    m = Moving()
    torch.set_num_threads(1)
    clip = 4.
    # Separate validation paths for the stabilized variant.
    a,b,_ = m.batch(128,np.random.default_rng(27351))
    rng = np.random.default_rng(27352)
    val = a+rng.normal(size=a.shape)
    y = b[:,-1]+np.sqrt(m.var)*rng.normal(size=len(a))
    choices = []
    for rvar in (1.,4.,16.):
        z,_ = ensemble(m,val,256,args.device,27353,rvar,clip)
        choices.append(dict(variance=rvar,clip=clip,rmse=np.mean((z-y)**2)**.5))
    selected = min(choices,key=lambda r:r["rmse"])["variance"]
    dump(args.out/"tuning.json",dict(validation_seeds=[27351,27352,27353],choices=choices,selected=selected))
    a = arrays(args.data/"signals.npz")["w"]
    obs = a+np.random.default_rng(27313+10000).normal(size=a.shape)
    truth = arrays(args.data/"test.npz")["y"][:len(obs)]
    rows,out = [],{}
    for n in (256,1024):
        z,_ = ensemble(m,obs,n,args.device,27340+n,selected,clip)
        out["stable_"+str(n)] = z
        rows.append(dict(n=n,seed=27340+n,clip=clip,variance=selected,rmse=np.mean((truth-z)**2)**.5))
        print(rows[-1],flush=True)
    table(args.out/"summary.csv",rows)
    np.savez_compressed(args.out/"predictions.npz",**out)

