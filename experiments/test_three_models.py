"""Small independent control checks. No training checkpoints or GPU needed."""
import unittest
import numpy as np
import three_models as m
import three_tray as tray
import three_trayfit as trayfit
import three_deck as deck


class Pilots(unittest.TestCase):
    def test_physics(self):
        self.assertEqual(m.checks()['cup_schedules'],20)
        for r in range(3):
            b=m.route(8,r,1)
            self.assertTrue((b.fine[0]==.24).all())
            np.testing.assert_allclose(b.fine[1:,-4:],b.edges[2:])

    def test_information_and_absorption(self):
        for n in [3,4,5,8]:
            truth=tray.build(601+n,n)
            blind=tray.build(601+n,n,False)
            self.assertNotIn('v',blind)
            np.testing.assert_array_equal(blind['leaf'],truth['leaf'])
            for hidden,known in zip(blind['op'],truth['op']):
                np.testing.assert_array_equal(hidden[2],known[2])
                np.testing.assert_array_equal(hidden[3],known[3]<=1)
                np.testing.assert_array_equal(hidden[5],known[5])
                self.assertTrue(np.all(known[3][~known[5]].min(1)==1))
            self.assertEqual(truth['v'],tray.rollout(truth,'oracle'))
            self.assertLessEqual(truth['v'],tray.rollout(truth,'mpc'))
            self.assertLessEqual(truth['v'],truth['open'])
            trayfit.backward([truth])

    def test_symmetric_transition(self):
        x=np.array([.1,-.32,.54])
        w=np.array([-.7,-.1,.8])
        np.testing.assert_allclose(deck.touch(x,w),deck.touch(-x,-w,48)[:,::-1],atol=1e-8)
        grid=deck.Grid(.08)
        np.testing.assert_allclose(grid.Q[1][:,:,:10],1)
        np.testing.assert_allclose(grid.Q[3][:,:,15],1)
        for i in [2,4,9]:
            np.testing.assert_allclose(grid.Q[i][:,:,:5],grid.Q[i][::-1,::-1,4::-1],atol=1.e-6)
        raw,_=deck.simulate(deck.noise(333,256),grid.at)
        self.assertTrue((raw['steps']>=2+3*raw['retry']).all())


if __name__=='__main__':
    unittest.main()
