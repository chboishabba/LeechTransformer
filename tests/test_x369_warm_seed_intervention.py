import unittest
import torch
from scripts.x369_warm_seed_intervention import rollout

class FrozenSeed(unittest.TestCase):
    def test_same_consumer(self):
        class Model:
            experts=1
            width=1
            def initial(self,s): return s[:,:2].reshape(-1,1,2,1)
            def advance(self,o,h): return h+o[:,None,None,None],h+o[:,None,None,None]
            def consume(self,y,h): return (y,h)
        s=torch.tensor([[1.,2.,0.,0.,0.,0.,0.,0.,0.]])
        b=torch.zeros(6,2);b[:2]=torch.eye(2)
        op=torch.tensor([[3.,4.]])
        a,h=rollout(Model(),s,op)
        z,k=rollout(Model(),s,op,b)
        self.assertTrue(torch.equal(h,k))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,z)))
        s[0,8]=1
        with self.assertRaisesRegex(ValueError,"signed seed"):rollout(Model(),s,op,b)
