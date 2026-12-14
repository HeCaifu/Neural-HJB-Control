"""Same causal summaries and reflection symmetry for polynomial and neural correction."""
from beam_moving import arrays,SIZES
from beam_filter import SEEDS,dump,table
from time import perf_counter
import itertools
from scipy.linalg import solve
import numpy as np

PAR = np.array([1.,-1,1,-1,1,1])
VIEWS = ("now","recent","history","physical","spectral")


def coords(d,view,signs):
    G = d["geom"]
    # Newest level and backward increments. Only measurement timestamps <=500 ms enter this estimate.
    dif = G[:,-2::-1]-G[:,:0:-1]
    seq = np.concatenate((G[:,-1:],dif),axis=1)
    if view=="gru":
        return np.concatenate((G,np.concatenate((np.zeros_like(dif[:,:1]),-dif[:,::-1]),1)),2),np.tile(PAR,2)
    if view=="spectral":
        return np.column_stack((G[:,-1,:4],d["pc"][:,:32])),np.r_[PAR[:4],signs[:32]]
    if view=="physical":
        return seq[:,:,:4].reshape(len(G),-1),np.tile(PAR[:4],13)
    k = {"now":1,"recent":3,"history":13}[view]
    return seq[:,:k].reshape(len(G),-1),np.tile(PAR,k)


def network(d,gru):
    from torch import nn
    if gru:
        class Temporal(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(d,48,batch_first=True)
                self.out = nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
            def forward(self,x):
                return self.out(self.gru(x)[0][:,-1])
        return Temporal()
    return nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                         nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))


def neural(view,n,sign,mu,sd,X,Y,folder,dev,seed):
    import torch
    torch.manual_seed(seed)
    gru = view=="gru"
    net = network(len(sign),gru).to(dev)
    sx = torch.tensor(sign,dtype=torch.float32,device=dev)
    x = [torch.tensor(a,dtype=torch.float32,device=dev) for a in X]
    y = [torch.tensor(a,dtype=torch.float32,device=dev) for a in Y]
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0002)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=5,factor=.4,min_lr=.00006)
    batch = 256 if n==4096 else 1024
    def predict(inp):
        a,b = net(torch.cat((inp,inp*sx),0)).flatten().chunk(2)
        return .5*(a+b)
    at,best = 0,float("inf")
    log = []
    start = perf_counter()
    for epoch in range(1,101):
        net.train()
        train = torch.zeros((),device=dev)
        for idx in torch.randperm(n,device=dev).split(batch):
            opt.zero_grad(set_to_none=True)
            loss = (predict(x[0].index_select(0,idx))-y[0].index_select(0,idx)).square().mean()
            loss.backward()
            opt.step()
            train += loss.detach()*len(idx)
        net.eval()
        with torch.no_grad():
            valid = float((predict(x[1])-y[1]).square().mean())
        sch.step(valid)
        log.append(dict(epoch=epoch,train=float(train)/n,valid=valid,lr=opt.param_groups[0]["lr"]))
        if valid<best:
            at,best = epoch,valid
            state = {k:v.detach().clone() for k,v in net.state_dict().items()}
        elif epoch-at>=15:
            break
    secs = perf_counter()-start
    net.load_state_dict(state)
    with torch.no_grad():
        preds = [torch.cat([predict(z) for z in w.split(1024)]).cpu().double().numpy() for w in x[2:]]
    key = f"nn_{n}_{view}_{seed}"
    table(folder/(key+".csv"),log)
    torch.save(dict(state={k:t.cpu() for k,t in state.items()},mu=torch.tensor(mu),sd=torch.tensor(sd),
                    sign=sx.cpu(),gru=gru),folder/(key+".pt"))
    return dict(key=key,n=n,view=view,seed=seed,epoch=at,epochs=epoch,valid=best,batch=batch,
                params=sum(t.numel() for t in net.parameters()),seconds=secs),preds


def structure(view,sign):
    """Nested bases. Keep all quadratic interactions and enrich the most recent time levels."""
    d = len(sign)
    order = {"now":8,"recent":5,"history":5,"spectral":6,"physical":6}[view]
    terms = []
    for deg in range(1,order+1):
        width = d
        if deg>=3:
            if view=="physical":
                width = {3:12,4:8,5:8,6:6}[deg]
            elif view=="spectral":
                width = {3:14,4:8,5:6,6:6}[deg]
            elif view!="now":
                width = {3:12,4:8,5:6}[deg]
        for comb in itertools.combinations_with_replacement(range(width),deg):
            if np.prod(sign[list(comb)])>0:
                terms.append((deg,comb))
    return terms


def basis(x,terms):
    H = np.empty((len(x),len(terms)),order="F")
    for i,(deg,idx) in enumerate(terms):
        v = H[:,i]
        v[:] = x[:,idx[0]]
        for j in idx[1:]:
            v *= x[:,j]
    return H


def polynomial(view,n,sign,mu,sd,X,Y,folder):
    tic = perf_counter()
    terms = structure(view,sign)
    order = np.array([k for k,c in terms])
    A,V = [basis(x,terms) for x in X[:2]]
    center = A.mean(0)
    scale = A.std(0).clip(1e-8)
    A -= center
    A /= scale
    V -= center
    V /= scale
    gram = A.T @ A
    rhs = A.T @ (Y[0]-Y[0].mean())
    del A
    valid_best = np.inf
    log = []
    for degree in range(1,max(order)+1):
        size = int((order<=degree).sum())
        penalties = [.0001,.01,.1,1,10,100,1000,10000]
        # One eigensystem for all ridge candidates.
        val,u = np.linalg.eigh(gram[:size,:size])
        B = u @ ((u.T @ rhs[:size])[:,None]/(val.clip(0)[:,None]+np.array(penalties)))
        scores = ((V[:,:size] @ B+(Y[0].mean()-Y[1])[:,None])**2).mean(0)
        for j,penalty in enumerate(penalties):
            row = dict(n=n,view=view,degree=degree,params=size+1,ridge=penalty,valid=scores[j])
            log.append(row)
            if scores[j]<valid_best:
                valid_best = scores[j]
                chosen = row.copy()
                coef = B[:,j]/scale[:size]
    k = len(coef)
    bias = Y[0].mean()-center[:k] @ coef
    key = f"poly_{n}_{view}"
    chosen.update(key=key,seconds=perf_counter()-tic)
    idx = np.full((k,chosen["degree"]),len(sign),np.int32)
    for i,(deg,comb) in enumerate(terms[:k]):
        idx[i,:deg] = comb
    table(folder/(key+".csv"),log)
    np.savez_compressed(folder/(key+".npz"),mu=mu,sd=sd,idx=idx,coef=coef,bias=bias)
    return chosen,[basis(x,terms[:k]) @ coef+bias for x in X[2:]]


def run(args):
    nn = args.stage=="nn"
    if nn:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    folder = args.out/"models"
    folder.mkdir()
    data = [arrays(args.data/(k+".npz")) for k in ("train","valid","test","fresh")]
    signs = arrays(args.data/"calibration.npz")["signs"]
    rows = []
    res = [{},{}]
    for n in SIZES:
        for view in VIEWS+(("gru",) if nn else ()):
            X = []
            for i,d in enumerate(data):
                raw,sign = coords(d,view,signs)
                X.append(raw[:n] if i==0 else raw)
            Y = [(d["y"]-d["lin"])[:n] for d in data[:2]]
            axes = (0,1) if view=="gru" else 0
            mu = X[0].mean(axes)*(sign>0)
            sd = np.mean((X[0]-mu)**2,axis=axes)**.5
            X = [(x-mu)/sd.clip(1e-8) for x in X]
            for seed in SEEDS if nn else (None,):
                base = (view,n,sign,mu,sd,X,Y,folder)
                row,preds = neural(*base,args.device,seed) if nn else polynomial(*base)
                print(row["key"],round(row["valid"]**.5,6),round(row["seconds"],2),flush=True)
                rows.append(row)
                table(args.out/"selection.csv",rows)
                for i,pred in enumerate(preds):
                    assert np.isfinite(pred).all()
                    res[i][row["key"]] = data[i+2]["lin"]+pred
            for i,name in enumerate(("test","fresh")):
                np.savez_compressed(args.out/(name+".npz"),**res[i])

