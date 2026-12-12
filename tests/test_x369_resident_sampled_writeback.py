import unittest
import torch
from torch import nn
from scripts.x369_export_sampled_writeback import fixed_core_state,require_fixed_core,snapshot,sampled_delta
from models.x369_reduced_connectome import conjugate

class ResidentSampledWriteback(unittest.TestCase):
    def test_fixed_words_and_chart_delta(self):
        class Action(nn.Module):
            def __init__(self,v):
                super().__init__();self.values=nn.Parameter(v.clone())
            def forward(self,x):return self.values@x
        class Core(nn.Module):
            def __init__(self):
                super().__init__();self.n=24
                I=torch.eye(24,dtype=torch.float64)
                self.M=Action(I);self.C=Action(I)
                for k in ("B","ports","H","D","P"):self.register_buffer(k,I.clone())
        c=Core()
        old=fixed_core_state(c);x=snapshot(c)
        A=torch.arange(576,dtype=torch.float64).reshape(24,24)*1e-5
        with torch.no_grad():c.C.values.add_(conjugate(A))
        require_fixed_core(old,c)
        target,delta=sampled_delta(x,snapshot(c),dict(C=torch.zeros_like(A),D=torch.zeros_like(A)))
        torch.testing.assert_close(delta,A,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(target,A,atol=1e-12,rtol=1e-12)
        with torch.no_grad():c.D[0,0]+=1
        with self.assertRaises(ValueError):require_fixed_core(old,c)
        with self.assertRaises(ValueError):sampled_delta(x,snapshot(c),dict(C=A,D=A))
