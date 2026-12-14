"""Independent finite stacked-observation check of the causal Gaussian reduction."""
from pathlib import Path
import argparse
import platform
import subprocess
import sys
import numpy as np
from scipy.linalg import solve
from beam_continuous import digest
from beam_filter import equilibrium,dump
from beam_continuous_model import Model,SD,K,M,D,draw
from beam_continuous_speed import compile_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    m = Model()
    b = m.b
    H = b.H[:4]
    F = np.stack([np.linalg.matrix_power(b.F,i) for i in range(K)])
    kernel = H @ F @ H.T
    lag = np.arange(K)[:,None]-np.arange(K)[None,:]
    cov = kernel[np.abs(lag)]
    cov[lag<0] = cov[lag<0].transpose(0,2,1)
    V = cov.transpose(0,2,1,3).reshape(K*4,K*4)
    V += np.diag(np.tile(SD[:4]**2,K))
    cross = np.concatenate([b.C @ f @ H.T for f in F[::-1]])
    op = compile_map(m)
    A = m.y[:,1:,:4].transpose(0,2,1).reshape(4*K,D+1)
    zz = m.z[-1,1:]
    def peak(x):
        return float(abs(x).max())
    obs = V+A @ m.cov @ A.T
    rhs = cross+A @ m.cov @ zz
    coef = solve(obs,rhs,assume_a="pos")
    risk = b.C @ b.C+zz @ m.cov @ zz-coef @ rhs
    direct = solve(V,A[:,:D],assume_a="pos")
    checks = dict(whitened_covariance=peak(op[:,:D].T @ V @ op[:,:D]-np.eye(D)),
            common_normal_equation=peak(V @ op[:,-1]-cross),
            vibration_variance=abs(float(b.C @ b.C-cross @ op[:,-1]-m.var)),
            likelihood_relative_error=peak(direct-op[:,:D] @ m.R)/peak(direct),
            signal_projection=peak(op[:,:D].T @ A[:,:D]-m.R),
            conditional_offset=peak(zz-A.T @ op[:,-1]-m.o),
            linear_normal_equation=peak(coef-op[:,-1]-op[:,:D] @ m.T @ m.slope),
            linear_risk=abs(float(risk-m.kfrisk)))
    h,s,p = draw(b,np.random.default_rng(27237),4096)
    idx = np.argsort(s,axis=1)
    x,y,z = np.take_along_axis(s,idx,axis=1).T
    py = np.take_along_axis(p,idx,axis=1)[:,1]
    j = np.arange(1,4.)[None,:]
    A = np.stack([x[:,None]**j-y[:,None]**j,z[:,None]**j-y[:,None]**j,
                  py[:,None]*j*y[:,None]**(j-1)],axis=-1)
    checks["determinant"] = peak(abs(np.linalg.det(A))-py*(z-x)*(y-x)**2*(z-y)**2)
    s = np.linspace(-1,1,257)
    true = np.array([equilibrium([(1+.75*u,72)])[-1] for u in s])
    checks["static_geometry"] = peak(true-(20-33.75*s*s+16.875*abs(s)**3))
    print(checks,flush=True)
    assert max(checks.values())<1e-7,checks
    files = [Path(__file__).with_name(f+".py") for f in
            ("beam_continuous_audit","beam_continuous_model","beam_continuous_speed","beam_filter_dynamic")]
    dump(args.out/"audit.json",dict(checks=checks,stacked_risk=float(risk),seed=27237,
         command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),python=platform.python_version(),
         numpy=np.__version__,sha256={p.name:digest(p) for p in files}))


if __name__=="__main__":
    main()

