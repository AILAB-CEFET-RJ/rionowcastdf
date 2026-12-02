"""Small CPU tests for the new evaluation kernels, using the installed project."""
import importlib,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
v=importlib.import_module('19_generate_evaluate_c00')
class QualificationTests(unittest.TestCase):
    def test_window_sum(self):
        x=np.arange(63).reshape(7,9)
        for k in (1,3,5):
            np.testing.assert_allclose(v.window_sum(x,k),np.lib.stride_tricks.sliding_window_view(x,(k,k)).sum((-1,-2)))
    def test_fss(self):
        y=np.ones((7,9)); mask=np.ones_like(y,dtype=bool); mask[3,4]=False
        terms=v.fss_terms(y,y,mask,.4,3)
        self.assertEqual(terms[0],0); self.assertGreater(terms[1],0); self.assertEqual(terms[2],26)
        terms=v.fss_terms(y,np.zeros_like(y),mask,.4,3)
        self.assertAlmostEqual(terms[0],terms[1])
    def test_crps(self):
        rng=np.random.default_rng(9); ens=rng.normal(size=(4,10)); y=rng.normal(size=10)
        expected=np.abs(ens-y).mean(0)-np.abs(ens[:,None]-ens[None,:]).mean((0,1))/2
        np.testing.assert_allclose(v.crps_ensemble(y,ens),expected,atol=1e-12)
    def test_seed(self):
        self.assertEqual(v.seed_for(42,0,0),v.seed_for(42,0,0));self.assertNotEqual(v.seed_for(42,0,0),v.seed_for(42,0,1))
if __name__=='__main__': unittest.main()
