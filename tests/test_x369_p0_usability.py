import unittest
from types import SimpleNamespace
import torch
from scripts.x369_p0_cache_probe import generate
from scripts.x369_p0_cadence import coverage

class Fake:
    cfg=SimpleNamespace(block_size=16)
    blocks=[object()]
    def eval(self):return self
    def __call__(self,x,**kw):
        past=kw.get("past_key_values")
        n=x.shape[1]+(past[0][0].shape[2] if past else 0)
        if past is not None:
            assert kw["past_expert_histories"][0].item()==n-1
        logits=torch.zeros(1,x.shape[1],8)
        logits[0,-1,n%8]=1
        k=torch.zeros(1,1,n,1)
        return logits,None,None,[(k,k)],[torch.tensor([[float(n)]])]

class Usability(unittest.TestCase):
    def test_cached_same_choices(self):
        args=(Fake(),[1,2],4,7,{},"cpu")
        a=generate(*args,False);b=generate(*args,True)
        self.assertEqual(a["ids"],[2,3,4,5])
        self.assertEqual(a,b)
        self.assertFalse(b["cache_equivalence_certified"])
    def test_eos_and_context(self):
        self.assertEqual(generate(Fake(),[1,2],4,2,{},"cpu",True)["ids"],[])
        with self.assertRaises(ValueError):generate(Fake(),[1]*16,1,2,{},"cpu",True)
    def test_coverage(self):
        q=coverage([{"row_indices":[0,1]},{"row_indices":[1,3]}],8)
        self.assertEqual(q["distinct_rows_seen"],3)
        self.assertEqual(q["row_draws"],4)
        self.assertEqual(q["equivalent_passes"],.5)
        with self.assertRaises(ValueError):coverage([{"row_indices":[8]}],8)
