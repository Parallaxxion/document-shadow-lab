import unittest
import numpy as np
from src.shadow import enhance,Config
class Invariants(unittest.TestCase):
 def test_constant(self):
  for v in [0,64,128,255]:
   x=np.full((40,50,3),v,np.uint8);self.assertTrue(np.array_equal(x,enhance(x)))
 def test_no_input_mutation(self):
  x=np.random.default_rng(7).integers(0,256,(61,70,3),dtype=np.uint8);backup=x.copy();y=enhance(x)
  self.assertTrue(np.array_equal(x,backup));self.assertEqual(y.dtype,np.uint8);self.assertEqual(y.shape,x.shape)
 def test_recovery_of_smooth_shading(self):
  x=np.full((120,200,3),230.,dtype=np.float32);shading=np.linspace(.4,1,200)[None,:,None];damaged=np.uint8(x*shading)
  out=enhance(damaged);self.assertLess(np.mean(abs(out.astype(float)-x)),np.mean(abs(damaged.astype(float)-x)))
 def test_invalid(self):
  with self.assertRaises(ValueError):enhance(np.zeros((20,20),np.uint8))
  with self.assertRaises(ValueError):enhance(np.zeros((20,20,3),np.uint8),config=Config(kernel=4))
if __name__=='__main__':unittest.main()
