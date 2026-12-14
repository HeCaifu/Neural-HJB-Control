"""Shared observations, supervision and candidate counts. CPU replay of all frozen heads."""
from beam_field import load,NT,NG,MID,WT,ANCHOR,SEEDS,dump,table
from beam_moving_fit import PAR,structure
from time import perf_counter
import numpy as np
from scipy.linalg import solve

TARGETS = ("mid","field")
CONFIGS = {"nn":[(3,24),(13,24),(3,48),(13,48)],
           "poly":[(3,.001),(13,10.),(3,1.),(13,100.)]}


def target(d,key):
    y = d["y"]-d["lin"]
    return y[:,:,MID:MID+1] if key=="mid" else y[:,:,1:-1]


def inputs(geom,k):
    """A common sequence of levels and first differences. Padding has zero difference."""
    a = geom.reshape(-1,13,6)[:,-k:,:]
    return np.concatenate((a,np.diff(a,axis=1,prepend=a[:,:1])),axis=-1)


def net(width,outdim):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(12,width,batch_first=True)
            self.out = nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,outdim))
        def forward(self,x):
            return self.out(self.rnn(x)[0][:,-1])
    return Net()


def torch_eval(model,x,mirror):
    import torch
    p,q = model(torch.cat((x,x*mirror),0)).chunk(2)
    return .5*(p+q.flip(1))


def neural(folder,d,v,key,num,seed,dev):
    import torch
    h,width = CONFIGS["nn"][num]
    torch.manual_seed(seed)
    x,z = inputs(d["geom"],h),inputs(v["geom"],h)
    sign = np.tile(PAR,2)
    mu = x.mean((0,1))*(sign>0)
    sd = np.mean((x-mu)**2,(0,1))**.5
    def cast(y):
        return torch.as_tensor(y,dtype=torch.float32,device=dev)
    mirror = cast(sign)
    x,z = cast((x-mu)/sd),cast((z-mu)/sd)
    y = cast(target(d,key)).flatten(0,1)
    valid_y = cast(target(v,key))
    model = net(width,y.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0002)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=2,factor=.4,min_lr=.0001)
    label = f"{key}_{num}_{seed}"
    denom = 40 if key=="field" else 1
    logs = []
    best = np.inf
    start = perf_counter()
    for epoch in range(1,73):
        model.train()
        total = torch.zeros((),device=dev)
        for idx in torch.randperm(len(x),device=dev).split(2048):
            opt.zero_grad(set_to_none=True)
            estimate = torch_eval(model,x.index_select(0,idx),mirror)
            loss = (estimate-y.index_select(0,idx)).square().sum(1).mean()/denom
            loss.backward()
            opt.step()
            total += loss.detach()*len(idx)
        if epoch%3:
            continue
        model.eval()
        with torch.no_grad():
            p = torch.cat([torch_eval(model,t,mirror) for t in z.split(8192)]).reshape_as(valid_y)
            mse = (p-valid_y).square().sum(2)/denom
            score = float(.5*(mse.mean()+mse[:,ANCHOR].mean()))
            logs.append(dict(epoch=epoch,loss=float(total)/len(x),validation=score,
                             anchor=float(mse[:,ANCHOR].mean()),segment=float(mse.mean())))
        schedule.step(score)
        if score<best:
            at,best,state = epoch,score,{k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
        elif epoch-at>=18:
            break
    elapsed = perf_counter()-start
    torch.save(dict(state=state,mu=torch.tensor(mu),sd=torch.tensor(sd),sign=mirror.cpu(),
                    width=width,steps=h,dim=y.shape[1]),folder/(label+".pt"))
    table(folder/(label+".csv"),logs)
    return dict(key=key,num=num,steps=h,width=width,seed=seed,epoch=at,epochs=epoch,valid=best,
                seconds=elapsed,params=sum(p.numel() for p in model.parameters()))


def infer_nn(folder,key,num,seed):
    import torch
    p = torch.load(folder/f"{key}_{num}_{seed}.pt",map_location="cpu",weights_only=True)
    model = net(p["width"],p["dim"])
    model.load_state_dict(p["state"])
    model.eval().double()
    mu,sd = p["mu"].numpy(),p["sd"].numpy()
    @torch.inference_mode()
    def evaluate(g):
        x = torch.as_tensor((inputs(g,p["steps"])-mu)/sd,dtype=torch.float64)
        return torch_eval(model,x,p["sign"].double()).numpy()
    return evaluate


def compress(x):
    # Non-redundant change of coordinates. Levels are recovered by cumulative subtraction.
    return np.column_stack((x[:,-1,:6],-x[:,:0:-1,6:].reshape(len(x),-1)))


def exponents(k):
    import itertools
    # Include both spatial parities. Same recent-exponent caps as experiment five.
    d = 6*k
    terms = []
    for degree,cap in [(1,d),(2,d),(3,12),(4,8)]:
        terms += list(itertools.combinations_with_replacement(range(cap),degree))
    return terms


def polynomial(folder,d,v,k):
    started = perf_counter()
    a = compress(inputs(d["geom"],k))
    b = compress(inputs(v["geom"],k))
    mu = a.mean(0)*(np.tile(PAR,k)>0)
    sd = np.mean((a-mu)**2,axis=0)**.5
    a,b = (a-mu)/sd,(b-mu)/sd
    signs = np.tile(PAR,k)
    terms = exponents(k)
    ymid = target(d,"mid").reshape(len(a),1)
    yfield = target(d,"field").reshape(len(a),-1)
    z = target(v,"field").reshape(len(b),-1)
    settings = [(num,alpha) for num,(lag,alpha) in enumerate(CONFIGS["poly"]) if k==lag]
    store = {num:dict(mu=mu,sd=sd,steps=k) for num,_ in settings}
    tests = {num:np.zeros((len(b),39)) for num,_ in settings}
    for parity in (1,-1):
        cterms = [c for c in terms if np.prod(signs[list(c)])==parity]
        idx = np.full((len(cterms),4),6*k,dtype=np.int32)
        weights = np.ones(len(cterms))
        for i,c in enumerate(cterms):
            idx[i,:len(c)] = c
            if k==13:
                weights[i] = 2.**(-max(0,max(c)//6-1))
        def make(x):
            H = np.empty((len(x),len(cterms)),order="F")
            for j,c in enumerate(cterms):
                H[:,j] = x[:,c[0]]
                for t in c[1:]:
                    H[:,j] *= x[:,t]
            return H
        H = make(a)
        center = H.mean(0) if parity==1 else np.zeros(len(cterms))
        scale = np.sqrt(np.mean((H-center)**2,axis=0)).clip(1e-8)
        H -= center
        H *= weights/scale
        Y = (yfield+parity*yfield[:,::-1])*.5
        Y0 = Y.mean(0) if parity==1 else np.zeros(39)
        G = H.T @ H
        rhs = H.T @ (Y-Y0)
        del H
        V = make(b)
        for num,alpha in settings:
            coef = solve(G+alpha*np.eye(len(G)),rhs,assume_a="pos")*(weights/scale)[:,None]
            offset = Y0-center @ coef
            prefix = "e" if parity==1 else "o"
            store[num].update({prefix+"idx":idx,prefix+"coef":coef,prefix+"bias":offset})
            tests[num] += V @ coef+offset
        del V
    elapsed = perf_counter()-started
    rows = []
    for num,alpha in settings:
        par = store[num]
        np.savez_compressed(folder/f"poly_{num}.npz",**par)
        # Each output column is an independent ridge problem. The centre fit is identical
        # to scalar supervision. Only hyperparameter choice can differ across objectives.
        for key in TARGETS:
            err = (tests[num]-z).reshape(-1,NT,39)
            mse = err[:,:,19]**2 if key=="mid" else (err**2).sum(2)/40
            score = .5*(mse.mean()+mse[:,ANCHOR].mean())
            params = (len(par["eidx"])+1) if key=="mid" else (len(par["eidx"])+1)*20+len(par["oidx"])*19
            rows.append(dict(key=key,num=num,steps=k,penalty=alpha,valid=score,seconds_two_fits=elapsed,params=params))
    return rows


def infer_poly(folder,key,num):
    p = load(folder/f"poly_{num}.npz")
    k = int(p["steps"])
    if key=="mid":
        idx,coef,bias = p["eidx"],p["ecoef"][:,19:20],p["ebias"][19:20]
    else:
        idx = np.vstack([p["eidx"],p["oidx"]])
        coef = np.vstack([p["ecoef"],p["ocoef"]])
        bias = p["ebias"]+p["obias"]
    def evaluate(g):
        x = (compress(inputs(g,k))-p["mu"])/p["sd"]
        x = np.column_stack((x,np.ones(len(x))))
        if len(g)<=8:
            return np.prod(x[:,idx],axis=2) @ coef+bias
        H = x[:,idx[:,0]]
        for j in range(1,4):
            H *= x[:,idx[:,j]]
        return H @ coef+bias
    return evaluate


def run(args):
    folder = args.out/"models"
    folder.mkdir()
    d,v = [load(args.data/(name+".npz"),["geom","lin","y"]) for name in ("train","valid")]
    rows = []
    if args.stage=="nn":
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        for num in (1,3,0,2):
            for key in ("field","mid"):
                for seed in SEEDS:
                    row = neural(folder,d,v,key,num,seed,args.device)
                    print(key,num,seed,round(row["valid"]**.5,6),round(row["seconds"],2),flush=True)
                    rows.append(row)
                    table(args.out/"selection.csv",rows)
    else:
        for k in (3,13):
            r = polynomial(folder,d,v,k)
            print(k,[(row["key"],row["num"],row["valid"]**.5) for row in r],flush=True)
            rows.extend(r)
            table(args.out/"selection.csv",rows)
    selected = {}
    for key in TARGETS:
        losses = [np.mean([r["valid"] for r in rows if r["key"]==key and r["num"]==num]) for num in range(4)]
        selected[key] = dict(scores=losses,best=int(np.argmin(losses)),
           recent=int(np.argmin(losses[::2]))*2,long=1+2*int(np.argmin(losses[1::2])))
    dump(args.out/"selected.json",selected)

