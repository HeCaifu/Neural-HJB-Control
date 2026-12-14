"""Neural Bellman recursion with only physical leaves for training."""
from three_tray import *
from types import SimpleNamespace


def backward(data,kind=None,seed=0,args=None,test=None):
    # Values after movement include two compulsory settling steps.
    v=np.stack([d['leaf'] for d in data]).reshape(len(data),len(P),2**MOVE,-1).mean(3)
    pred=[[] for d in (test or [])]
    pos=0
    for t in reversed(range(MOVE)):
        _,child,_,_=TREE[t]
        count=2**t
        valid=child>=0
        multi=np.flatnonzero(valid.sum(1)>1)
        q=v.reshape(len(data),len(v[0]),count,2).mean(-1)[:,child].transpose(0,1,3,2)
        q=np.where(valid[None,:,None,:],q,2.)
        # Forced branches retain their unique physical or fitted continuation.
        v=np.take_along_axis(q,valid.argmax(1)[None,:,None,None],axis=3)[...,0]
        if not len(multi):continue
        nodes=[d['op'][pos] for d in data]
        assert all(o[0]==t for o in nodes)
        y=q[:,multi].reshape(-1,3)
        if kind is None:
            np.testing.assert_allclose(y,np.vstack([o[3] for o in nodes]),atol=1.e-7)
            v[:,multi]=q[:,multi].min(3)
        else:
            assert all(o[3].dtype==bool and len(o[4])==0 for o in nodes)
            x=np.vstack([o[2] for o in nodes])
            alive=np.concatenate([o[5] for o in nodes])
            assert np.all(y[~alive].min(1)==1)
            path=args.out/f't{t}'
            path.mkdir(exist_ok=True)
            net=train(SimpleNamespace(train=args.train or 680,out=path),
                      torch.tensor(x[alive]),torch.tensor(y[alive],dtype=torch.float32),kind,seed+1000*t)
            with torch.no_grad():
                est=net(torch.tensor(x)).sigmoid().numpy()
                est=np.where(y<=1,est,2.).min(1)
                v[:,multi]=np.where(alive,est,1.).reshape(len(data),len(multi),count)
                z=np.stack([d['op'][pos][2] for d in test])
                resp=net(torch.tensor(z.reshape(-1,z.shape[-1]))).sigmoid().numpy()
                for bank,r in zip(pred,resp.reshape(len(test),-1,3)):bank.append(r)
        pos+=1
    if kind is None:
        np.testing.assert_allclose(v.ravel(),[d['v'] for d in data])
    else:
        return [np.vstack(p) for p in pred]


def run(a):
    start=time.perf_counter()
    train_data=[build(720000+i,[2,4,6][i%3],False) for i in range(360)]
    blind=[build(a.test+4*i+j,n,False) for i in range(a.paths) for j,n in enumerate([3,4,5,8])]
    # Reference values are used for independent evaluation only.
    test=[build(a.test+4*i+j,n) for i in range(a.paths) for j,n in enumerate([3,4,5,8])]
    backward(test[:8])
    rows=[dict(n=d['n'],seed=a.test+i,optimal=d['v'],mpc=rollout(d,'mpc')) for i,d in enumerate(test)]
    print('simulation and checks',time.perf_counter()-start,flush=True)
    fits={}
    for kind in ['set','shuffled']:
        for seed in (a.seed,227,331):
            start=time.perf_counter()
            pred=backward(train_data,kind,seed,a,blind)
            name=f'{kind}_{seed}'
            err=[]
            for r,d,p in zip(rows,test,pred):
                r[name]=rollout(d,kind,p)
                assert r['optimal']<=r[name] and np.isfinite(p).all()
                v=np.vstack([o[3] for o in d['op']])
                valid=(v<=1)&np.concatenate([o[5] for o in d['op']])[:,None]
                err.extend(abs(v[valid]-p[valid]))
            fits[name]=dict(seconds=time.perf_counter()-start,mae=float(np.mean(err)))
            print(name,fits[name],np.mean([r[name] for r in rows]),flush=True)
            save(a.out/'risks.csv',rows)
            write_json(a.out/'fits.json',fits)
