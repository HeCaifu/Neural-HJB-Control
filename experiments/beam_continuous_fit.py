"""Same causal statistics, reflection symmetry and validation split for both regressors."""
from beam_continuous import arrays, SIZES
from beam_filter import SEEDS,dump,table
from beam_continuous_model import D
import time
import numpy as np
from scipy.linalg import solve
from itertools import combinations_with_replacement

VIEWS = ("five","eleven","geometry")


def geometry(m,x):
    # Only linear estimates of the first three moments; no latent load inputs.
    mom = m.mu[:3]+x @ (m.T.T @ m.R @ m.cov[:-1,:3])
    u,v,t = mom.T
    u = np.clip(u,-.9999,.9999)
    v = np.clip(v,u*u+1e-7,1-1e-7)
    t = np.clip(t,-v+(u+v)**2/(1+u),v-(u-v)**2/(1-u))
    var = v-u*u
    skew = (t-3*u*v+2*u**3)/var
    delta = np.sqrt(skew**2+4*var)
    a,b = u+(skew-delta)/2,u+(skew+delta)/2
    y = np.clip((u-t)/(1-v),-1,1)
    # On this beam sag(s) = 20 - 33.75*s^2 + 16.875*|s|^3.
    def sag(s):
        return 20-33.75*s*s+16.875*abs(s)**3
    g = ((b-u)*sag(a)+(u-a)*sag(b))/delta
    h = sag(1)+(1-v)/np.maximum(1-y*y,1e-12)*(sag(y)-sag(1))
    baseline = mom @ m.o[:3]-(m.off+x @ m.slope)
    return np.column_stack((g+baseline,h+baseline))


def design(m,x,view):
    if view=="eleven":
        return x,m.signs
    if view=="five":
        return x[:,:5],m.signs[:5]
    return np.column_stack((x[:,:5],geometry(m,x))),np.r_[m.signs[:5],1.,1.]


def exponents(signs,view):
    # Complete polynomials in the leading coordinates. Higher degrees are cheaper
    # if pure-noise interactions are limited. The low-order candidates are full.
    dim = len(signs)
    degree = {"five":12,"eleven":4,"geometry":10}[view]
    base = {"five":5,"eleven":4,"geometry":4}[view]
    exps = []
    def build(k,powers,total,weighted,parity):
        if total>base and weighted>degree:
            return
        if k==dim:
            if total>0 and parity==1:
                exps.append((total if total<=base else max(weighted,base+1),powers))
            return
        weight = 1 if k<3 or view=="eleven" else 2
        for power in range(0,degree-total+1):
            build(k+1,powers+[power],total+power,weighted+power*weight,parity*signs[k]**power)
    build(0,[],0,0,1.)
    return sorted(exps)


def basis(x,exps):
    # Products of normalized probabilists' Hermite polynomials, followed by
    # training-set column standardization. No transform uses test moments.
    maximum = np.max(exps,axis=0)
    factors = []
    for j,p in enumerate(maximum):
        row = [np.ones(len(x)),x[:,j]]
        for k in range(2,p+1):
            row.append((x[:,j]*row[-1]-np.sqrt(k-1)*row[-2])/np.sqrt(k))
        factors.append(row)
    mat = np.ones((len(x),len(exps)),order="F")
    for i,e in enumerate(exps):
        for j in np.flatnonzero(e):
            mat[:,i] *= factors[j][e[j]]
    return mat


def polynomial(view,X,y,signs,n,folder):
    tic = time.perf_counter()
    spec = exponents(signs,view)
    rank = np.array([i for i,e in spec])
    exps = np.array([e for i,e in spec])
    d = (2,3,4) if view=="eleven" else ((2,3,4,5,6,8,10,12) if view=="five" else (2,3,4,6,8,10))
    H = basis(X[0],exps)
    V = basis(X[1],exps)
    mu = H.mean(0)
    sd = H.std(0).clip(1e-10)
    H -= mu
    H /= sd
    V -= mu
    V /= sd
    G = H.T @ H
    rhs = H.T @ (y[0]-y[0].mean())
    del H
    best = np.inf
    records = []
    for deg in d:
        k = int((rank<=deg).sum())
        for penalty in (.00001,.001,.1,1.,10.,100.,1000.):
            beta = solve(G[:k,:k]+penalty*np.eye(k),rhs[:k],assume_a="pos")
            mse = np.mean((V[:,:k] @ beta+y[0].mean()-y[1])**2)
            records.append(dict(n=n,view=view,degree=deg,penalty=penalty,columns=k,valid=mse))
            if mse<best:
                keep = (k,beta,records[-1].copy())
                best = mse
    k,beta,row = keep
    coef = beta/sd[:k]
    offset = y[0].mean()-mu[:k] @ coef
    row["seconds"] = time.perf_counter()-tic
    key = f"poly_{view}_{n}"
    np.savez_compressed(folder/(key+".npz"),exps=exps[:k],coef=coef,offset=offset)
    table(folder/(key+".csv"),records)
    pp = [basis(a,exps[:k]) @ coef+offset for a in X[2:]]
    return row,pp


def network(dim):
    from torch import nn
    return nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                         nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))


def neural(view,X,y,signs,n,folder,dev,seed):
    import torch
    torch.manual_seed(seed)
    key = f"nn_{view}_{n}_{seed}"
    batch = 256 if n<=4096 else 1024
    mu = X[0].mean(0)*(signs>0)
    sd = np.sqrt(np.mean((X[0]-mu)**2,0)).clip(1e-8)
    sign = torch.tensor(signs,device=dev,dtype=torch.float32)
    xx = [torch.tensor((a-mu)/sd,device=dev,dtype=torch.float32) for a in X]
    yy = [torch.tensor(v,device=dev,dtype=torch.float32) for v in y[:2]]
    net = network(len(signs)).to(dev)
    def model(a):
        b = torch.cat((a,a*sign),dim=0)
        p,q = net(b).view(-1).chunk(2)
        return .5*(p+q)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=6,factor=.4,min_lr=.00005)
    best = float("inf")
    logs = []
    tic = time.perf_counter()
    for epoch in range(1,121):
        net.train()
        running = torch.zeros((),device=dev)
        for idx in torch.randperm(n,device=dev).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = (model(xx[0].index_select(0,idx))-yy[0].index_select(0,idx)).square().mean()
            loss.backward()
            opt.step()
            running += loss.detach()*len(idx)
        net.eval()
        with torch.no_grad():
            val = float((model(xx[1])-yy[1]).square().mean())
        scheduler.step(val)
        logs.append(dict(epoch=epoch,training=float(running)/n,validation=val,lr=opt.param_groups[0]["lr"]))
        if val<best:
            best,at,state = val,epoch,{k:v.detach().clone() for k,v in net.state_dict().items()}
        elif epoch-at>=17:
            break
    elapsed = time.perf_counter()-tic
    net.load_state_dict(state)
    with torch.no_grad():
        pp = [model(a).double().cpu().numpy() for a in xx[2:]]
    torch.save(dict(state={k:v.cpu() for k,v in state.items()},mu=torch.tensor(mu),sd=torch.tensor(sd),
                    signs=sign.cpu()),folder/(key+".pt"))
    table(folder/(key+".csv"),logs)
    return dict(n=n,view=view,seed=seed,epoch=at,total_epochs=epoch,batch=batch,
                parameters=sum(p.numel() for p in net.parameters()),valid=best,seconds=elapsed),pp


def fit(m,args):
    if args.stage=="neural":
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    folder = args.out/"models"
    folder.mkdir()
    data = [arrays(args.data/(name+".npz")) for name in ("train","valid","test","fresh")]
    rows = []
    result = [{},{}]
    for n in SIZES:
        for view in VIEWS:
            design_data = [design(m,d["x"][:n] if j==0 else d["x"],view) for j,d in enumerate(data)]
            X = [u for u,s in design_data]
            signs = design_data[0][1]
            y = [data[0]["residual"][:n],data[1]["residual"]]
            for seed in (SEEDS if args.stage=="neural" else (None,)):
                if args.stage=="neural":
                    row,pp = neural(view,X,y,signs,n,folder,args.device,seed)
                    name = f"nn_{view}_{n}_{seed}"
                else:
                    row,pp = polynomial(view,X,y,signs,n,folder)
                    name = f"poly_{view}_{n}"
                rows.append(row)
                print(name,round(row["valid"]**.5,6),round(row["seconds"],2),flush=True)
                table(args.out/"selection.csv",rows)
                for i,v in enumerate(pp):
                    pred = data[i+2]["linear"]+v
                    assert np.isfinite(pred).all()
                    result[i][name] = pred
    for i,name in enumerate(("test","fresh")):
        np.savez_compressed(args.out/(name+".npz"),**result[i])

