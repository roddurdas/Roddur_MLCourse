"""Scientific convention and real neural-density checks; no atmospheric surrogates."""
import unittest
import numpy as np
import torch
from vasist.settings import BENCHMARK,LOWER,UPPER,physical,prior
from vasist.network import Estimator

class Conventions(unittest.TestCase):
    def test_benchmark_matches_published_table_with_rounding(self):
        t=physical(BENCHMARK)
        np.testing.assert_allclose(t[[13,12,11]],[330.6,484.7,687.6],rtol=.015)
        self.assertAlmostEqual(t[15],-7.506,places=3)

    def test_hierarchical_prior(self):
        u=prior(np.random.default_rng(81),10000); t=physical(u)
        self.assertTrue(np.all(t[:,13]<=t[:,12]))
        self.assertTrue(np.all(t[:,12]<=t[:,11]))
        pphot_log=-t[:,15]/t[:,14]-6
        self.assertTrue(np.all((-3<=pphot_log)&(pphot_log<=2)))
        self.assertAlmostEqual(pphot_log.mean(),-.5,delta=.08)

    def test_density_gradient_and_sample(self):
        torch.set_num_threads(2); torch.manual_seed(10)
        model=Estimator(379,compact=True)
        theta=torch.tensor(prior(np.random.default_rng(9),4),dtype=torch.float32)
        x=torch.randn(4,379)
        loss=-model(theta,x).mean()
        self.assertTrue(torch.isfinite(loss)); loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        with torch.no_grad():
            sample=model.sample(x[0],4)
            self.assertEqual(sample.shape,(4,16)); self.assertTrue(torch.isfinite(sample).all())
            self.assertTrue(torch.isfinite(model(sample,x[0].expand(4,-1))).all())

    def test_prt3_cloud_scaling_is_relative_to_equilibrium(self):
        from vasist.simulator import Simulator
        from types import SimpleNamespace
        sim=Simulator.__new__(Simulator)
        sim.c=SimpleNamespace(r_jup_mean=6.9911e9,pc=3.0856775814913674e18)
        params=sim.parameters(BENCHMARK)
        self.assertEqual(params['eq_scaling_Fe(s)'].value,-.86)
        self.assertEqual(params['eq_scaling_MgSiO3(s)'].value,-.65)
        self.assertNotIn('log_X_cb_Fe(s)',params)

if __name__=='__main__': unittest.main()
