import unittest
import torch
from scripts.x369_affine_phase_intervention import compare
from unittest.mock import patch

class RecurrentComparison(unittest.TestCase):
    def test_original_control(self):
        class Fake:
            def initial(self,s):return s[:,None,None,:]
            def advance(self,o,h):
                z=h+o[:,None,None,:]
                return z,z,torch.zeros(len(o),1,dtype=torch.long),torch.ones(len(o),1),torch.ones(len(o),1)
            def consume(self,v,h):return (h.flatten(1),)*3
        rows=[dict(split="train",word="a"),dict(split="composition",word="a")]
        def fake_batch(rs,*args):
            return torch.tensor([[1.,2.,3.]]*len(rs)),torch.zeros(len(rs),1,3),torch.full((len(rs),3),2)
        with patch("scripts.x369_affine_phase_intervention.batch",fake_batch):
            a=compare(Fake(),Fake(),rows,"cpu",1)
        for q in a.values():
            self.assertEqual(q["route_mismatch"],0)
            self.assertEqual(q["sign_mismatch"],0)
            self.assertEqual(q["logit_max"],[0.,0.,0.])
            self.assertEqual(q["new_correct"],[1,1,1])
