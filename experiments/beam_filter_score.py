"""Read-only scoring of frozen E2 predictions. No model selection using test labels."""
import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path
from beam_filter import dump, table, SEEDS
import numpy as np

REF = Path("results/windows_ryzen7h260_cpu/20261213_beam_filter_v1")
REPS = 5000
BS = 27116


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def weights():
    """One row per stratified resample. Reuse for all estimators on the same history."""
    rng = np.random.default_rng(BS)
    counts = np.empty((REPS,4096), np.float64)
    for j in range(4):
        for i in range(REPS):
            counts[i,j::4] = np.bincount(rng.integers(0,1024,1024),minlength=1024)
    return counts/4096


def interval(row,key,samples):
    row[key+"_lo"],row[key+"_hi"] = np.quantile(samples,[.025,.975])


def evaluate(source,w,pair=None):
    cfg = source.name
    kind,view = cfg[0],cfg[1:]
    record = next(r for r in read(REF/"check"/"integral.csv") if r["kind"]+r["view"]==cfg)
    oracle = float(record["bayes_mse"])
    lin = float(record["lmmse"])
    gap = lin-oracle
    active = gap/lin>=.01
    with np.load(REF/"confirm"/(kind+"_paths.npz")) as ref:
        assert np.array_equal(ref["load"],np.arange(4096)%4)
        y,b,l,v,low,high = (ref[view+"_"+s] for s in ("y","bayes","linear","risk","low","high"))
    with np.load(source/"predictions.npz") as f:
        preds = dict(f)
    val = {r["name"]:float(r["validation_score"]) for r in read(source/"training.csv")}
    if pair:
        with np.load(pair/"predictions.npz") as f:
            assert np.array_equal(f["truth"],preds["truth"])
            assert np.array_equal(f["linear"],preds["linear"])
            preds.update(dict(f))
        val.update({r["name"]:float(r["validation_score"]) for r in read(pair/"training.csv")})
    targets = preds.pop("truth")
    assert np.max(abs(targets[512:]-y))<1e-5
    assert np.max(abs(preds["linear"][512:]-l))<1e-5
    groups = {"M0":["bayes"], "M1":["linear"]}
    selections = {}
    if "ridge" in val:
        selections = {"M4":min(("ridge","boost"),key=val.get),
                      "poly":min((name for name in val if name.startswith("poly")),key=val.get)}
    for name in val:
        id_ = name.rsplit("_",1)[0]
        groups.setdefault(id_,[]).append(name)
    for method,name in selections.items():
        groups[method] = [name]
    raw,excess,width,coverage = {},{},{},{}
    single = []
    err = (l-y)**2
    for method,names in groups.items():
        if "_" in method:
            assert names==[method+"_"+str(i) for i in SEEDS]
        losses,extra,widths,covers = [],[],[],[]
        for name in names:
            if name=="bayes":
                pred = b
                widths.append((high-low).mean())
                covers.append(np.mean((low<=y)&(y<=high)))
            else:
                pred = l if name=="linear" else preds[name][512:]
                rank = int(np.ceil(.95*513))
                q = np.sort(abs(preds[name][:512].astype(float)-targets[:512]))[rank-1]
                widths.append(2*q)
                covers.append(np.mean(abs(pred-y)<=q))
            loss,d = (pred-y)**2,(pred-b)**2
            losses.append(loss)
            extra.append(d)
            if method not in selections:
                single.append(dict(cfg=cfg,name=name,mse=loss.mean(),rmse=np.sqrt(loss.mean()),
                           raw_decrease_pct=100*(1-loss.mean()/err.mean()),extra=d.mean(),
                           capture_pct=(100*(1-d.mean()/gap) if method!="M1" else 0.) if active else None,
                           cover=covers[-1],width=widths[-1]))
        raw[method],excess[method] = np.mean(losses,0),np.mean(extra,0)
        width[method],coverage[method] = np.mean(widths),np.mean(covers)
    stacked = np.stack([*raw.values(),*excess.values()],axis=1)
    reps = w @ stacked
    rb,eb = np.split(reps,2,axis=1)
    ri = dict(zip(groups,rb.T))
    ei = dict(zip(groups,eb.T))
    rows,byload,pairs = [],[],[]
    for method,names in groups.items():
        loss,d = raw[method],excess[method]
        risk = lin if method=="M1" else oracle+d.mean()
        row = dict(cfg=cfg,method=method,selection=selections.get(method,""),runs=len(names),
                   bayes_risk=oracle,linear_risk=lin,headroom_pct=100*gap/lin,
                   mse=loss.mean(),rmse=np.sqrt(loss.mean()),sample_bayes_risk=v.mean(),
                   extra=d.mean(),projected_mse=risk,projected_rmse=np.sqrt(risk),
                   raw_decrease_pct=100*(1-loss.mean()/err.mean()),
                   projected_decrease_pct=100*(1-risk/lin),
                   capture_pct=100*(lin-risk)/gap if active else None,
                   width_mm=width[method],coverage=coverage[method])
        interval(row,"raw_decrease_pct",100*(1-ri[method]/ri["M1"]))
        x = gap-ei[method] if method!="M1" else np.zeros(REPS)
        interval(row,"projected_decrease_pct",100*x/lin)
        interval(row,"capture_pct",100*x/gap)
        if not active:
            row["capture_pct_lo"]=row["capture_pct_hi"]=None
        rows.append(row)
        for j,c in enumerate("ABCD"):
            byload.append(dict(cfg=cfg,method=method,load=c,rmse=np.sqrt(loss[j::4].mean()),
                               extra=d[j::4].mean(),mse=loss[j::4].mean()))
    for a,b_ in [("M3_32","M1"),("M3_32","M0"),("M3_32","M4"),("M3_32","poly"),
                 ("M3_32","MLP_32"),("M3_32","M2_32"),("M3_32","M3scalar_32"),
                 ("MLP_32","poly"),("M2_32","M1"),("M3scalar_32","M1"),
                 ("Pair_2","M1"),("Pair_2","M0"),("Pair_2","M3_32"),("Pair_2","poly")]:
        if b_ not in raw or a not in raw:
            continue
        r = dict(cfg=cfg,first=a,second=b_,mse_diff=(raw[a]-raw[b_]).mean(),
                 extra_diff=(excess[a]-excess[b_]).mean())
        interval(r,"mse_diff",ri[a]-ri[b_])
        interval(r,"extra_diff",ei[a]-ei[b_])
        pairs.append(r)
    return rows,single,byload,pairs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--views",nargs="+")
    p.add_argument("--pair",type=Path,help="Include exploratory R0F fits in the same paired analysis.")
    p.add_argument("--timing",action="store_true")
    args = p.parse_args(argv)
    import json
    views = args.views or json.loads((args.source/"manifest.json").read_text(encoding="utf-8"))["views"]
    for cfg in views:
        assert (args.source/cfg/"done.json").is_file(),cfg
    args.out.mkdir(parents=True,exist_ok=False)
    w = weights()
    data = [evaluate(args.source/cfg,w,args.pair if cfg=="R0F" else None) for cfg in views]
    for name,rows in zip(("summary","individual","classes","paired"),zip(*data)):
        table(args.out/(name+".csv"),sum(rows,[]))
    files = [Path(__file__),args.source/"manifest.json"]
    files += [args.source/cfg/file for cfg in views for file in ("predictions.npz","training.csv")]
    if args.pair:
        files += [args.pair/file for file in ("predictions.npz","training.csv")]
    dump(args.out/"score.json",dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),
         numpy=np.__version__,python=sys.version,repetitions=REPS,bootstrap_seed=BS,
         sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in files}))
    if args.timing:
        from beam_filter_latency import measure
        measure(args.source,args.pair,args.out)


if __name__=="__main__":
    main()

