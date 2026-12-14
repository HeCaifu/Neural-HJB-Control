"""Reproduce paired comparisons and audit the information-relaxation bound."""
from beam_stage1 import Beam, R, PENALTY, condensed, write_json
import numpy as np
import scipy
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys, hashlib, argparse, subprocess, platform, json, csv
from pathlib import Path

BASE=['lqr','det','gauss','cov']
LABEL={'lqr':'截断 LQR','det':'确定性 MPC','gauss':'高斯 MPC','cov':'反馈协方差 MPC',
       's17':'网格 17','s25':'网格 25','s33':'网格 33','tight33':'网格 33（强化下界）'}


def asjson(path):
    return json.loads(path.read_text(encoding='utf8'))


def storecsv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ratio(a,b):
    # Percent cost reduction over b. Paired delta method, not an average of path ratios.
    r=a.mean()/b.mean()
    return 100*(1-r),float(100*np.std(a-r*b,ddof=1)/np.sqrt(len(a))/b.mean())


def check_cost(b):
    # The full path gradient in the relaxed optimization must be the derivative
    # with the action sequence held independent. Check against direct simulation.
    rng=np.random.default_rng(941254)
    noise=rng.normal(size=(b.N,4))@np.linalg.cholesky(b.W).T
    u=rng.normal(size=b.N)*.3
    v=rng.normal(size=b.N)
    def sim(a):
        x=b.x0
        states=[]
        for i in range(b.N):
            x=b.F@x+b.D*a[i]+noise[i]
            states.append(x)
        return np.array(states)
    Q=b.weights[1:,None,None]*b.Q
    Q[-1]+=b.G
    H,_,_,Z,_,w,margin=condensed(b,0)
    def cost(a):
        x=sim(a)
        y=(x@b.C.T).ravel()-margin
        return .5*(np.einsum('ti,tij,tj',x,Q,x)+b.h*R*a@a+w@(np.maximum(y,0)**2))
    X=sim(u)
    g=b.h*R*u
    p=np.zeros(4)
    for j in reversed(range(b.N)):
        p=Q[j]@X[j]+b.F.T@p
        g[j]+=b.D@p
    y=(X@b.C.T).ravel()-margin
    deriv=(g+(np.maximum(0,y)*w)@Z)@v
    eps=1.e-6
    err=abs(deriv-(cost(u+eps*v)-cost(u-eps*v))/(2*eps))
    pred=cost(u)+g@v+.5*v@H@v+.5*w@(np.maximum(y+Z@v,0)**2-np.maximum(y,0)**2)
    assert err<2.e-7 and abs(pred-cost(u+v))<1.e-9
    # In the unconstrained, penalty-free LQ case use actual Riccati martingale
    # increments. The relaxed pathwise first derivative must vanish identically.
    x=b.x0
    xs=[]
    for i in range(b.N):
        a=-b.K[i]@x
        x=b.F@x+b.D*a+noise[i]
        xs.append((x,a))
    adj=np.zeros(4)
    residual=0.
    for j in reversed(range(b.N)):
        x,a=xs[j]
        adj=b.F.T@adj+Q[j]@x-b.P[j+1]@noise[j]
        residual=max(residual,abs(b.h*R*a+b.D@adj))
    assert residual<1e-10
    return dict(derivative_error=float(err),quadratic_change_error=float(abs(pred-cost(u+v))),
                LQ_stationarity_error=float(residual))


def makeplot(rows,out):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(12.5,5.2),gridspec_kw={'width_ratios':[1,1]})
    fig.subplots_adjust(top=.74,left=.147,right=.97,wspace=.19,bottom=.20)
    fig.text(.04,.91,'四吊点柔性梁   |   预判未来约束值多少？',fontsize=18,weight='bold',color='#132c42')
    fig.text(.04,.83,'与各控制器相比，网格动态规划平均节省的成本（%）。两幅图横轴尺度不同，线段为逐项配对 95% 区间。',fontsize=11,color='#344d63')
    y=np.arange(6)
    for j,cols in enumerate([['lqr','det'],['gauss','cov']]):
        a=ax[j]
        for i,key in enumerate(cols):
            data=[r for r in rows if r['base']==key and r['steps']==16]
            m=np.array([r['save_pct'] for r in data])
            s=np.array([r['se_pct'] for r in data])
            color=[['#386cbb','#739cbe'],['#c45829','#007c71']][j][i]
            a.errorbar(m,y+.12*(2*i-1),xerr=1.96*s,lw=1.6,fmt='o',color=color,label=LABEL[key],capsize=3)
        a.set_yticks(y,[f"扰动 {r['sigma']:.2f}   限幅 {r['cap']:.2f}" for r in data] if j==0 else ['']*6)
        a.set_ylim(5.55,-.55)
        a.axvline(0,color='#62758a',lw=.9)
        a.set_axisbelow(True)
        a.grid(axis='x',color='#e4eaef')
        for yy in (1.5,3.5):
            a.axhline(yy,color='#e2e7ef')
        a.legend(loc='lower left',bbox_to_anchor=(0,-.31),frameon=False,ncol=2)
        a.spines[['left','bottom']].set_visible(False)
        a.tick_params(length=0,pad=7,labelsize=10)
    fig.text(.04,.022,'每组 4,096 条配对轨迹，每条 2.4 秒、16 次决策。目标同时计入模态振动、越界幅度、控制能耗和终端状态。',fontsize=10,color='#344d63')
    fig.savefig(out/'paired.png',dpi=140)
    plt.close(fig)

def confirm(root,out,prior):
    """Pair additional covariance MPC with the separate 49^4 controller on the exact same noises."""
    details=dict(command=subprocess.list2cmdline(['python',*sys.argv]),paired={},source_sha256=
                 hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=sys.version,
                 scipy=scipy.__version__,numpy=np.__version__)
    outrows=[]
    assert asjson(prior/'run.json')['seed']==637219
    for sig in (.18,.36,.6):
        folder=root/f'paired8192_{sig:g}'
        for cap in (.35,1.1):
            case=f'd4_s{sig:g}_c{cap:g}'
            result=asjson(folder/'run.json')
            row=result['results'][case]
            ref=asjson(prior/case/'model.json')
            assert ref['noise_hash']==row['noise_hash']
            b=Beam(4,sig,cap,16,8)
            for key,val in b.info().items():
                assert np.allclose(ref[key],val)
            p1=prior/case/'49.npz'
            p2=folder/(case+'.npz')
            details['paired'][case]=dict(noise=row['noise_hash'],mpc_command=result['command'],
                dp_sha256=hashlib.sha256(p1.read_bytes()).hexdigest(),
                mpc_sha256=hashlib.sha256(p2.read_bytes()).hexdigest())
            with np.load(p1) as grid,np.load(p2) as mpc:
                assert len(grid['cost'])==len(mpc['cost'])==8192
                r,se=ratio(grid['cost'],mpc['cost'])
                h=100*(grid['hit']-mpc['hit'])
                err=h.std(ddof=1)/np.sqrt(len(h))
                outrows.append(dict(sigma=sig,cap=cap,save_pct=r,low95=r-1.96*se,high95=r+1.96*se,
                              dp_mean=grid['cost'].mean(),mpc_mean=mpc['cost'].mean(),
                              dp_hit=grid['hit'].mean(),mpc_hit=mpc['hit'].mean(),extra_hits_pp=h.mean(),
                              hit_low95=h.mean()-1.96*err,hit_high95=h.mean()+1.96*err))
                print(case,'pct',round(r,4),round(1.96*se,4),'extra pp',round(h.mean(),4))
    out.mkdir(parents=True,exist_ok=False)
    storecsv(out/'replication.csv',outrows)
    write_json(out/'replication.json',details)


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--confirm',type=Path)
    args=p.parse_args(argv)
    root=args.root
    out=args.out
    if args.confirm:
        return confirm(root,out,args.confirm)
    audit=dict(command=subprocess.list2cmdline(['python',*sys.argv]),python=sys.version,system=platform.platform(),
               numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,
               source={f:hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest() for f in
                       ('lift_check.py','lift_mpc.py','lift_summary.py','beam_stage1.py')},
               checks={},test_seed=941254,max_mpc_gap=0.,max_dual_correction=0.)
    summaries=[]
    comps=[]
    for steps,slug,mpc in [(16,'tight33','cov'),(32,'halfgrid','halfcov')]:
        source=asjson(root/slug/'run.json')
        z=norm.ppf(1-.05/(2*(24 if steps==16 else 4)))
        for case,r in sorted(source['results'].items()):
            sig,cap=[float(s[1:]) for s in case.split('_')[1:]]
            meta=dict(steps=steps,sigma=sig,cap=cap)
            b=Beam(4,sig,cap,steps,source['sub'])
            audit['checks'][f'{case}_{steps}']=check_cost(b)
            noise=b.noise(source['paths'],source['seed'])
            assert hashlib.sha256(noise.tobytes()).hexdigest()==r['noise_hash']
            audits=asjson(root/mpc/'run.json')['results'][case]
            assert audits['noise_hash']==r['noise_hash']
            audit['max_mpc_gap']=max(audit['max_mpc_gap'],audits['max_solver_gap'])
            audit['max_dual_correction']=max(audit['max_dual_correction'],r['dual_correct_max'])
            with np.load(root/slug/(case+'.npz')) as vals:
                dp=dict(vals)
            paths=len(dp['cost'])
            assert dp['dual_gap'].min()>-1e-9
            actions=dp['actions']
            replay=b.simulate(noise,lambda k,x:actions[k])
            for key in replay:
                assert np.max(abs(replay[key]-dp[key]))<1e-11
            logs={slug:dp,mpc:np.load(root/mpc/(case+'.npz'))}
            if steps==16:
                folder=root/'mpc'/case
                prev=asjson(folder/'model.json')
                assert prev['noise_hash']==r['noise_hash']
                for key,val in b.info().items():
                    assert np.allclose(prev[key],val),key
                for method in ('s17','s25','s33'):
                    log=asjson(root/method/'run.json')['results'][case]
                    assert log['noise_hash']==r['noise_hash']
                    logs[method]=np.load(root/method/(case+'.npz'))
                assert np.max(abs(dp['cost']-logs['s33']['cost']))<1.e-9
                for method in BASE[:-1]:
                    logs[method]=np.load(folder/(method+'.npz'))
                    for stats in asjson(folder/(method+'.json')).get('solver',[]):
                        audit['max_mpc_gap']=max(audit['max_mpc_gap'],stats['max_gap'])
                # Match a fresh LQR run element by element, including the substep cost.
                lqr=b.simulate(noise,lambda k,x:np.clip(-x@b.K[k],-cap,cap))
                for key in ('cost','hit','fine'):
                    assert np.max(abs(lqr[key]-logs['lqr'][key]))<1e-10
            for method,vals in logs.items():
                q=dict(**meta,method=method,paths=paths,**{key:float(vals[key].mean()) for key in
                        ['cost','fine','hit','node_hit','sat','peak','effort','quad','terminal','penalty']})
                q['cost_se']=float(vals['cost'].std(ddof=1)/np.sqrt(paths))
                q['gap_pct']=q['gap_se_pct']=q['dual_lower']=''
                if 'dual_lower' in vals:
                    q['gap_pct'],q['gap_se_pct']=ratio(vals['dual_lower'],vals['cost'])
                    q['dual_lower']=float(vals['dual_lower'].mean())
                summaries.append(q)
            for method in BASE if steps==16 else [mpc]:
                vals=logs[method]
                m,se=ratio(dp['cost'],vals['cost'])
                opt,soe=ratio(dp['dual_lower'],vals['cost'])
                fine,fe=ratio(dp['fine'],vals['fine'])
                hits=(dp['hit']-vals['hit'])*100
                h,se_h=float(hits.mean()),float(hits.std(ddof=1)/np.sqrt(paths))
                comps.append(dict(**meta,base=method,paths=paths,save_pct=m,se_pct=se,
                  low95=m-1.96*se,high95=m+1.96*se,ideal_upper_est_pct=opt,ideal_upper_se=soe,
                  ideal_family_lower_pct=m-z*se,ideal_family_upper_pct=opt+z*soe,
                  fine_saving_pct=fine,fine_se=fe,extra_hits_pp=h,hit_low95=h-1.96*se_h,hit_high95=h+1.96*se_h))
                print(case,steps,method,*[round(v,4) for v in [m,m-1.96*se,m+1.96*se,opt,m-z*se,opt+z*soe,fine,h]])
    assert len(comps)==28 and len(summaries)==56
    out.mkdir(parents=True,exist_ok=False)
    storecsv(out/'summary.csv',summaries)
    storecsv(out/'paired.csv',comps)
    write_json(out/'audit.json',audit)
    makeplot(comps,out)
