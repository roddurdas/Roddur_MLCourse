"""Tiny temporary numerical fixture tests checkpoint resume and every plotting path.

Fixture arrays are NOT atmosphere results and never enter results/ or the repository.
"""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import h5py
import numpy as np
from vasist.settings import prior,BENCHMARK,SCALE,SIGMA_CODE

class Workflow(unittest.TestCase):
    def test_train_resume_evaluate_and_plot(self):
        from vasist.training import train
        from vasist.evaluation import evaluate
        from vasist.figures import plot_results
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'fixture.h5'; rng=np.random.default_rng(8)
            identity=dict(test_fixture_only=True,resolution=400)
            import json
            with h5py.File(data,'w') as f:
                f.attrs['identity']=json.dumps(identity)
                f['theta']=prior(rng,100).astype('f4')
                f['flux']=rng.uniform(0,1,(100,379)).astype('f4')
                f['split']=np.array([0]*90+[1]*9+[2],dtype='u1')
                f['status']=np.ones(100,dtype='i1')
                f['wavelength_um']=np.linspace(.95,2.45,379)
                f['benchmark_flux']=np.full(379,1e-16)
            args=SimpleNamespace(data=str(data),out=str(root/'run'),device='cpu',threads=2,
                seed=1,epochs=1,steps=1,validation_steps=1,batch_size=4,sigma=SIGMA_CODE,
                compact=True,resume=False)
            train(args); self.assertTrue((root/'run/last.pt').exists())
            args.resume=True; args.epochs=2; train(args)
            eval_args=SimpleNamespace(data=str(data),checkpoint=str(root/'run/best.pt'),
                out=str(root/'evaluation'),device='cpu',threads=2,seed=2,
                posterior_samples=64,coverage_cases=1,coverage_samples=4,
                multinest=None,skip_spectra=True)
            evaluate(eval_args)
            directory=root/'evaluation'; p=np.load(directory/'posterior.npz')
            self.assertEqual(p['theta'].shape,(64,16))
            # Exercise physical plot rendering only, with an explicit test fixture.
            np.savez(directory/'predictive.npz',cloudy=np.full((4,379),1e-16),
                cloudless=np.full((4,379),2e-16),pressure_bar=np.logspace(-6,3,20),
                temperature=np.full((4,20),1000),temperature_truth=np.full(20,1000))
            plot_results(directory)
            for stem in ['fig02_corner_and_PT','fig03_posterior_predictive',
                         'fig04_cloudless_counterfactual','fig05_coverage']:
                self.assertGreater((directory/'figures'/f'{stem}.png').stat().st_size,1000)

if __name__=='__main__': unittest.main()
