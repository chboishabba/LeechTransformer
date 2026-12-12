import unittest
from types import SimpleNamespace
import torch
from scripts.x369_formal_causal_completion import decode

class CausalCompletion(unittest.TestCase):
    def test_no_suffix_and_budget(self):
        class Tok:
            def encode(self,s):return [1]*len(s)
            def decode(self,ids):return str(ids)
            def eos_id(self):return 3
            def bos_id(self):return 1
            def unk_id(self):return 0
        class Model:
            cfg=SimpleNamespace(block_size=6,vocab_size=4)
            def eval(self):return self
            def __call__(self,x):
                assert x.shape[1]<=6
                out=torch.zeros(1,x.shape[1],4);out[:,:,-2]=1
                return (out,)
        t=dict(id="x",family="lean",split="development",mode="proof-body",
               prefix="abcdef",suffix="secret")
        r=decode(Model(),Tok(),t,"cpu",2)
        self.assertEqual(r["generated_ids"],[2,2])
        self.assertEqual(r["dropped_prefix_tokens"],2)
        self.assertFalse(r["suffix_used"])
        self.assertFalse(r["kernel_acceptance"])
