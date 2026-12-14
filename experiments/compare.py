"""--scan 为农田航带仿真。--sleeve 已淘汰。--execution 为金融备选。无参数复算旧权重。"""
import sys
from pathlib import Path
if __name__ == "__main__" and sys.argv[1:2] == ["--beam-joint-dims"]:
    from beam_joint_dims import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-budget-audit"]:
    from beam_budget_audit import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-ceiling"]:
    from beam_ceiling import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-transport-audit"]:
    from beam_transport_audit import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-four"]:
    from beam_four import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-field"]:
    from beam_field import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-moving"]:
    from beam_moving import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-continuous"]:
    from beam_continuous import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-filter-pair"]:
    from beam_filter_pair import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-filter-score"]:
    from beam_filter_score import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-filter-net"]:
    from beam_filter_net import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-filter"]:
    from beam_filter import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-equal"]:
    from beam_equal import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-same"]:
    from beam_same import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-peak"]:
    from beam_peak import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--three"]:
    from three_models import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-severity"]:
    from beam_severity import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-confirm"]:
    from beam_confirm import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-findings"]:
    from beam_findings import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-exit-price"]:
    from beam_exit_price import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-exit-eval"]:
    from beam_exit_eval import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-modes"]:
    from beam_modes import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-exit"]:
    from beam_exit import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--lift-limits"]:
    from lift_limits import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--lift-hybrid-report"]:
    from lift_hybrid_report import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--lift-preview"]:
    from lift_preview import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--lift-hybrid"]:
    from lift_hybrid import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--lift-summary"]:
    from lift_summary import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--lift-mpc"]:
    from lift_mpc import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--lift-check"]:
    from lift_check import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:3] == ["--beam-net","cov"]:
    from beam_net_cov import main
    main(sys.argv[3:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:3] == ["--beam-net","audit"]:
    from beam_net_audit import main
    main(sys.argv[3:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-logdims"]:
    from beam_logdims import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-logloss"]:
    from beam_logloss import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-net"]:
    from beam_stage2 import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--beam-grid"]:
    from beam_stage1 import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--hjb-advantage"]:
    from hjb_advantage import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--box-verify"]:
    from hjb_box_verify import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--box-deltas"]:
    from hjb_box_deltas import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--box-report"]:
    from hjb_box_report import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--box-eval"]:
    from hjb_box_eval import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--box-reference"]:
    from hjb_box_ref import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--hjb-box"]:
    from hjb_box import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--hjb-surrogate"]:
    from hjb_surrogate import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--hjb-family"]:
    from hjb_family import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--hjb-structured"]:
    from hjb_structured import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--hjb-sweep"]:
    from hjb_sweep import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--transport-net-check"]:
    from transport_net_check import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--transport-nets"]:
    from transport_nets import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--transport-audit"]:
    from transport_audit import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--transport-probe"]:
    from transport_probe import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--explain-scan"]:
    from scan_example import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--loops"]:
    from scan_loops import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--scan"]:
    from scan import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--sleeve"]:
    from sleeve import main
    main(sys.argv[2:])
    raise SystemExit

if __name__ == "__main__" and sys.argv[1:2] == ["--execution"]:
    from execution import main
    main(sys.argv[2:])
    raise SystemExit

SOLVERS = Path(__file__).resolve().parents[1] / "solvers"
sys.path.insert(0, str(SOLVERS))
from hjb_solver import *
torch.set_num_threads(1)
ck=torch.load(SOLVERS / "hjb_cpu.pt",map_location='cpu',weights_only=True)
# 固定增益控制的精确二阶矩递推
k=np.arange(1,20001)/10000
m=np.ones_like(k); energy=np.zeros_like(k)
for i in range(20):
    energy+=dt*k*k*m/2
    m=(1-dt*k)**2*m+dt*sigma**2
J=energy+m/2
a=J.argmin()
print("P gain, RMS, energy, J, excess",k[a],m[a]**.5,energy[a],J[a],J[a]-j_grid)
print("continuous, grid",v_star,j_grid)
for key,w,fn in [('pinn',32,pinn_action),('direct',24,direct_action)]:
    errors=[]
    for seed in seeds:
        model=mlp(w);model.load_state_dict(ck[key][seed])
        errors.append(evaluate_robot(lambda t,x:fn(model,t,x))[3])
    print(key,errors,np.mean(errors),j_grid+np.mean(errors),'vs P',1-(j_grid+np.mean(errors))/J[a],'grid share',(j_grid-v_star)/(j_grid-v_star+np.mean(errors)))
# 100D：同一网络配对比较不同更新频率，再比较同频采样的连续最优律。
# 拉普拉斯积分 s=z/(1+r^2+2*d*tau)，Gauss-Legendre 积分区间 0<=z<=80
def nodes(n):
    z,w=np.polynomial.legendre.leggauss(n)
    return torch.tensor(40*(1+z)),torch.tensor(40*w)
quad=nodes(48)
def gain(r,tau,q=quad):
    z,w=q
    r=r[:,None]
    s=z/(1+r+2*dim*tau)
    b=1+4*tau*s
    weight=w*torch.exp(-s-r*s/b-0.5*dim*torch.log(b))
    return 2*(weight*s/b).sum(1)/weight.sum(1)
@torch.no_grad()
def experiment():
    model=mlp(16);model.load_state_dict(ck['bsde'][11]);model.double()
    gen=torch.Generator().manual_seed(91003)
    out=[];err=0.
    for _ in range(16):
        dw=torch.randn(80,512,dim,generator=gen).double()/math.sqrt(80)
        costs=[]
        for n,ref in [(20,False),(40,False),(80,False),(20,True)]:
            x=torch.zeros_like(dw[0]); e=0
            for i,dw_i in enumerate(dw.reshape(n,80//n,512,dim).sum(1)):
                r=x.square().sum(1)
                if ref:
                    c=gain(r,1-i/n)
                    if _==0:err=max(err,(c-gain(r,1-i/n,nodes(96))).abs().max().item())
                else:
                    c=radial_coefficient(model,torch.full_like(r,i/n),r)/sqrt2
                u=-c[:,None]*x
                e=e+u.square().sum(1)/n
                x=x+2*u/n+sqrt2*dw_i
            costs.append(e+torch.log((1+x.square().sum(1))/2))
        out.append(torch.stack(costs,1))
    x=torch.cat(out)
    print('gain check',err)
    for i,j in [(0,1),(0,2),(0,3)]:
        print('NN20 minus',('NN20','NN40','NN80','sampled feedback20')[j],mean_ci(x[:,i]-x[:,j]))
    print('V',radial_reference(100),ck['y0'])
experiment()
