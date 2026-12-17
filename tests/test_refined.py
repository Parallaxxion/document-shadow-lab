"""Input contracts and equivalence of the refined background implementation."""
import unittest
import numpy as np
from src.shadow import Config, enhance
from src.refined import enhance_refined

class RefinedContracts(unittest.TestCase):
    def test_zero_protection_preserves_established_estimator(self):
        # Test a photograph-like random field with narrow strokes and a smooth
        # shadow, and a tiny legal image to exercise reflective boundaries.
        rng=np.random.default_rng(73)
        images=[rng.integers(0,256,(3,4,3),dtype=np.uint8), rng.integers(0,256,(121,203,3),dtype=np.uint8)]
        for x in images:
            cfg=Config(kernel=41,sigma=7.)
            self.assertTrue(np.array_equal(enhance(x,'proposed',cfg),enhance_refined(x,cfg,0)))
    def test_uniform_page_does_not_change(self):
        for value in [0,64,128,255]:
            x=np.full((31,47,3),value,np.uint8)
            self.assertTrue(np.array_equal(x,enhance_refined(x)))
    def test_output_contract_and_no_mutation(self):
        x=np.random.default_rng(6).integers(0,256,(63,81,3),dtype=np.uint8)
        original=x.copy();out,diag=enhance_refined(x,diagnostics=True)
        self.assertTrue(np.array_equal(original,x));self.assertEqual(out.shape,x.shape)
        self.assertEqual(out.dtype,np.uint8)
        self.assertTrue(np.isfinite(diag['gain']).all())
        self.assertGreaterEqual(float(diag['gain'].min()),1.)
        self.assertLessEqual(float(diag['gain'].max()),3.)
    def test_rejects_invalid_input_and_protection(self):
        for p in [-.01,1.01,float('nan')]:
            with self.assertRaises(ValueError):enhance_refined(np.zeros((4,4,3),np.uint8),protection=p)
        for x in [None,np.zeros((2,4,3),np.uint8),np.zeros((4,4),np.uint8),np.zeros((4,4,3),float)]:
            with self.assertRaises(ValueError):enhance_refined(x)

if __name__=='__main__':unittest.main()
