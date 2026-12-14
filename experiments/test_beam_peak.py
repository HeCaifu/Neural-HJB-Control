"""Tests for pathwise accounting, output statistics and the modal monitoring model."""
import unittest
import torch
import numpy as np
from beam_peak import increment,channel,check
from beam_peak_eval import inputs,paired,simulate,ModalBeam,route,summary


class PeakTests(unittest.TestCase):
    def test_telescope_and_flag(self):
        rng=np.random.default_rng(191)
        path=torch.tensor(rng.normal(.0,.02,(513,24))).clamp_min(0.)
        path[0]=0
        m=torch.zeros(len(path),dtype=path.dtype)
        cost=m.clone()
        for step in path.T:
            inc=increment(m,step,1.,.25)
            self.assertTrue((inc>=0).all())
            cost+=inc
            m=torch.maximum(m,step)
        z=path.amax(1)/.02
        torch.testing.assert_close(cost,(z>0).double()+z+.25*z.square())
        self.assertEqual(float(cost[0]),0.)
        torch.testing.assert_close(increment(m,m,.7,.2),torch.zeros_like(m))

    def test_independent_individual_paths(self):
        b=ModalBeam(64)
        b.N=17
        n=9
        x=np.zeros((n,b.d))
        w=b.noise(n,91838)
        rid=np.arange(n)%3
        u=np.random.default_rng(44).uniform(-1.1,1.1,(n,17))
        r=simulate((b,x,w,rid),replay=u)
        for i in range(n):
            state=x[i].copy()
            pr=route(8,int(rid[i]))
            s=[]
            for j,h in enumerate(pr.fine.reshape(-1,4)):
                state=b.Fs@state+b.Ds*u[i,j//8]+w[j,i]
                s.extend((b.C@state-h).tolist())
            self.assertAlmostEqual(r['peak'][i],max(max(s),0.),places=11)
            self.assertAlmostEqual(.009*np.sum(u[i,:pr.N]**2),r['effort'][i],places=11)
            self.assertEqual(r['hit'][i],float(max(s)>0.))

    def test_ratio_and_denominator(self):
        n=200
        def case(k,amount):
            h=(np.arange(n)<k).astype(float)
            return dict(hit=h,peak=h*amount,effort=h*.02,steps=np.full(n,12),route=np.ones(n))
        pairs,common=paired(None,case(95,.02),case(105,.03),'ref',128)
        self.assertAlmostEqual(pairs[0]['diff'],-5.)
        self.assertAlmostEqual(pairs[1]['diff'],-.01)
        self.assertAlmostEqual(pairs[1]['hi'],-.01)
        self.assertEqual(common['common'],95)
        self.assertEqual(common['avoided'],10)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA-dependent quadrature')
    def test_tensor_backup(self):
        check()


if __name__=='__main__':unittest.main()
