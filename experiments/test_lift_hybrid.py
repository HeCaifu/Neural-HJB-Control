"""Numerical checks on the short-window objective, independent of the trained weights."""
from lift_hybrid import Plan, N, CASES, R, PENALTY, beam, bounds, choice, np
from scipy.stats import norm
import unittest


def evaluate_sequence(b,k,x,u,kind):
    # Direct propagation of all costs, including the covariance contributions
    # that are independent of u and therefore absent from the optimizer.
    mean = x.copy()
    S = np.zeros((4,4))
    total = 0.
    for i in range(k,N):
        F = b.F-np.outer(b.D,b.K[i])
        if i-k < len(u):
            action = u[i-k]
            if kind == 'gauss':
                F = b.F
        else:
            action = -b.K[i]@mean
        second = action**2
        if i-k >= len(u) or kind == 'cov':
            second += b.K[i]@S@b.K[i]
        total += b.h*R*second/2
        mean = b.F@mean + b.D*action
        S = F@S@F.T+b.W
        d = b.C@mean-b.edges[i+1]
        sd = np.sqrt(np.diag(b.C@S@b.C.T))
        price = ((d**2+sd**2)*norm.cdf(d/sd)+sd*d*norm.pdf(d/sd)).sum()
        total += b.weights[i+1]*(PENALTY*price+.5*(mean@b.Q@mean+np.trace(S@b.Q)))
    return total+.5*(mean@b.G@mean+np.trace(S@b.G))


class HybridTests(unittest.TestCase):
    def test_analytic_tail(self):
        rng = np.random.default_rng(718)
        for case in CASES:
            b = beam(case)
            for k in (0,5,12,15):
                for model,H in [('gauss',2),('cov',4)]:
                    p = Plan(b,k,H,model,bounds(b,'limited'),None,True)
                    x = rng.normal(size=4)*b.sig
                    u = rng.uniform(-1,1,(2,p.n))*p.cap
                    f = (x@p.L)[None]
                    m = (x@p.C+p.e)[None]
                    compact = p.objective(u,f,m)
                    full = [evaluate_sequence(b,k,x,v,model) for v in u]
                    self.assertAlmostEqual(compact[1]-compact[0],full[1]-full[0],places=10)
                    g,_ = p.eval(u,f,m)
                    for j in range(p.n):
                        dv = np.eye(p.n)[j]*1e-6
                        check = (p.objective(u+dv,f,m)-p.objective(u-dv,f,m))/2e-6
                        np.testing.assert_allclose(g[:,j],check,rtol=1e-6,atol=1e-8)

    def test_forecast_only_changes_future(self):
        b = beam('tight')
        cap = bounds(b,'limited')
        for k,plan in enumerate(choice(b,cap,'blind_gauss_2_nn',None).plans):
            self.assertEqual(plan.cap[0],cap[k])
            self.assertTrue(np.all(plan.cap[1:]==b.cap))
        np.testing.assert_array_equal(cap,bounds(b,'limited'))
