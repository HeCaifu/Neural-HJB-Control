"""Single-path CPU latency of frozen R0F estimators, including linear filtering."""
import hashlib
import platform
import subprocess
import sys
import time
from pathlib import Path
from beam_filter_net import Regressor, torch, np, commands, table, dump, REFERENCE
from beam_filter_features import Beam, schedule, simulate, prepare, SCORE


def measure(root,pair,out):
    torch.set_num_threads(1)
    src = root/"R0F"
    b = Beam()
    means = b.templates("R",8)
    _,H,steps = schedule(b,means,"0F")
    filt = prepare(b,"0F",*means)[2]
    y,_ = simulate(b,means,"R",27113,np.arange(4),0)
    obs = y[:,0,:4]
    cmd = torch.tensor(commands("R",0))
    with np.load(REFERENCE/"confirm"/"R_paths.npz") as f:
        recorded = {"M0":f["0F_bayes"][0],"M1":f["0F_linear"][0]}
    with np.load(src/"predictions.npz") as f:
        for m in ("M2","M3","M3scalar","MLP"):
            recorded[m] = f[f"{m}_32_11"][512]
    with np.load(pair/"predictions.npz") as f:
        recorded["Pair"] = f["Pair_2_11"][512]
    rows = []
    with torch.inference_mode():
        for method in recorded:
            if method=="Pair":
                st = torch.load(pair/"models"/"Pair_2_11.pt",weights_only=True)
                weight = (st["transform"] @ st["head.weight"].T).numpy()
                bias = st["head.bias"].numpy()-st["mean"].numpy() @ weight
                offset = st["weights"].numpy()
            elif method not in ("M1","M0"):
                st = torch.load(src/"models"/f"{method}_32_11.pt",map_location="cpu",weights_only=True)
                mu,scale = st["mean"],st["scale"]
                net = Regressor(scale.numel()+(0 if method=="MLP" else 3),32,method=="MLP")
                net.load_state_dict(st["state"])
                net.eval()

            def path():
                costs = []
                h = None
                state,dot = np.zeros(16),np.zeros(4)
                for k in range(SCORE+1):
                    tic = time.perf_counter_ns()
                    if method!="M2":
                        y0,gain,loggain,avg,slope,W1,W2,proj = steps[k]
                        e = obs[k]-y0-state @ H.T
                        if method in ("M3","M3scalar"):
                            white = e @ W1-dot @ W2
                        state += e @ gain
                        dot += e @ loggain
                        common = state @ b.C
                        state = state @ b.F.T
                        if method=="M0":
                            logits = dot-filt[k][3]
                            p = np.exp(logits-logits.max())
                            result = common+(p @ filt[k][4])/p.sum()
                        else:
                            result = common+avg+dot @ slope
                            if method in ("M3","MLP","Pair"):
                                c = dot @ proj
                    if method in ("M2","M3","M3scalar"):
                        if method=="M2":
                            vals = obs[k]
                            result = st["base_mean"][k].item()
                        else:
                            vals = np.concatenate((white,[result],c if method=="M3" else []))
                        inp = (torch.as_tensor(vals,dtype=torch.float32)-mu[k])/scale
                        inp = torch.cat((inp,cmd[k])).view(1,1,-1)
                        r,h = net.net(inp,h)
                        result += net.head(r).item()
                    if method=="MLP" and k==SCORE:
                        result += net((torch.tensor(c,dtype=torch.float32)-mu[k])/scale).item()
                    if method=="Pair" and k==SCORE:
                        j = int(c[2]<0)
                        result += offset[j]*np.tanh(c @ weight[:,j]+bias[j])+offset[2]*(1-2*j)-c @ offset
                    costs.append((time.perf_counter_ns()-tic)/1000)
                return costs,result
            for _ in range(2):
                path()
            tic = time.perf_counter()
            times = []
            for _ in range(20):
                costs,p = path()
                times.append(costs)
            elapsed = time.perf_counter()-tic
            delta = abs(p-recorded[method])
            assert delta<1e-4,(method,delta)
            values = np.array(times)
            query = values[:,-1]
            rows.append(dict(method=method,cpu_step_us=np.median(values),cpu_p95_us=np.quantile(values,.95),
                         score_us=np.median(query),score_p95_us=np.quantile(query,.95),
                         paths_per_second=20/elapsed,frames_per_second=20*(SCORE+1)/elapsed,
                         replay_delta_mm=delta))
    table(out/"latency.csv",rows)
    dump(out/"timing.json",dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),
         threads=1,warmup=2,paths=20,seed=27113,init=11,platform=platform.platform(),cpu=platform.processor(),
         torch=str(torch.__version__),numpy=np.__version__,python=sys.version,
         sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))

