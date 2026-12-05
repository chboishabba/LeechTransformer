import unittest
import torch
from models.model import LeechAttention,LeechConfig
from models.x369_sparse_credit import SparseCredit
from scripts.x369_muon_control import MuonControl

class SparseCreditTests(unittest.TestCase):
    def make(self):
        torch.manual_seed(369)
        return LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,
            block_size=8,bias=True,dropout=0.,attention_mode="fibre")).double().eval()

    def compare(self,mask):
        a=self.make();x=torch.randn(2,7,48,dtype=torch.float64,requires_grad=True)
        y=a(x,attention_mask=mask)[0]
        v=torch.randn_like(y);params=[x]+list(a.parameters())
        g=torch.autograd.grad((y*v).sum(),params,allow_unused=True)
        owner=SparseCredit(1,0.,0.)
        a._sparse_credit_owner=owner
        try:
            z=a(x,attention_mask=mask)[0]
            h=torch.autograd.grad((z*v).sum(),params,allow_unused=True)
        finally:del a._sparse_credit_owner
        torch.testing.assert_close(y,z,atol=1e-11,rtol=1e-11)
        for g0,h0 in zip(g,h):
            if g0 is None:self.assertIsNone(h0)
            else:torch.testing.assert_close(g0,h0,atol=1e-10,rtol=1e-10)
        if mask is None:self.assertEqual(owner.replayed_sites,28)
        else:self.assertEqual(owner.dense_mask_sites,49)

    def test_full_cut_gradients(self):self.compare(None)
    def test_mask_exact_consumer(self):self.compare(torch.ones(7,7,dtype=torch.bool))

    def test_sparse_selection_reopens_live_current_leaf(self):
        a=self.make();x=torch.zeros(1,7,48,dtype=torch.float64,requires_grad=True)
        owner=SparseCredit(16,1e9,.99);a._sparse_credit_owner=owner
        try:y=a(x)[0];y.sum().backward()
        finally:del a._sparse_credit_owner
        self.assertEqual(owner.replayed_sites,7)
        self.assertGreater(owner.max_mass,0)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.norm()),0)

    @unittest.skipUnless(hasattr(torch.optim,"Muon"),"installed Muon unavailable")
    def test_muon_resume(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks=torch.nn.ModuleList([torch.nn.Linear(4,4)])
                self.readout=torch.nn.Linear(4,2)
            def forward(self,x):return self.readout(self.blocks[0](x))
        torch.manual_seed(6);a=Toy();x=torch.randn(3,4)
        opt=MuonControl(a,.001,.001)
        def step(m,o):
            o.zero_grad();m(x).square().mean().backward();o.step()
        step(a,opt)
        import copy
        b=copy.deepcopy(a);q=MuonControl(b,.001,.001)
        q.load_state_dict(copy.deepcopy(opt.state_dict()))
        step(a,opt);step(b,q)
        for p,r in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,r,rtol=0,atol=0)
        with self.assertRaises(ValueError):
            MuonControl(b,.002,.001).load_state_dict(opt.state_dict())

if __name__=="__main__":unittest.main()
