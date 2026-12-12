import unittest
import torch
from models.model import LeechConfig,LeechAttention
from models.x369_rank_fibre import fit_basis,RankFibre

class RankFibreTest(unittest.TestCase):
    def test_known_joint_rowspace(self):
        W=torch.zeros(48,24,dtype=torch.float64);W[:,0]=torch.arange(48);W[:,2]=1
        U=fit_basis(W,2)
        torch.testing.assert_close(W@U.T@U,W,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(U@U.T,torch.eye(2,dtype=W.dtype),rtol=1e-12,atol=1e-12)
    def test_full_rank_original_fibre(self):
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,bias=True,attention_mode="fibre")).double().eval()
        x=torch.randn(1,5,24,dtype=torch.float64)
        with torch.no_grad():
            ref,_=a(x,use_cache=True);o=RankFibre(a,24)
            y,p=o.forward(a,x[:,:2],None,True,None)
            z,q=o.forward(a,x[:,2:],p,True,None)
            torch.testing.assert_close(torch.cat((y,z),1),ref,atol=1e-12,rtol=1e-12)
            self.assertEqual(q.x.shape,(1,5,24))


    def test_selective_exact_reopen_all_and_fallback(self):
        from models.x369_rank_fibre import SelectiveRankFibre
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,bias=True,attention_mode="fibre")).double().eval()
        x=torch.randn(1,5,24,dtype=torch.float64)
        with torch.no_grad():
            ref,_=a(x,use_cache=True)
            for fraction in (0.,1.):
                o=SelectiveRankFibre(a,6,0.,fraction)
                _,p=o.forward(a,x[:,:4],None,True,None)
                y,q=o.forward(a,x[:,4:],p,True,None)
                torch.testing.assert_close(y,ref[:,4:],atol=1e-11,rtol=1e-11)
                self.assertTrue(torch.equal(q.x,x))
                self.assertEqual(o.receipt()["reopened_sites"],5)
    def test_real_quotient_bound(self):
        from models.x369_rank_fibre import output_envelope
        gen=torch.Generator().manual_seed(369)
        for _ in range(32):
            s=torch.randn(1,2,1,7,generator=gen,dtype=torch.float64)
            e=torch.randn(s.shape,generator=gen,dtype=s.dtype)*.2
            v=torch.randn(1,2,7,3,generator=gen,dtype=s.dtype)
            dv=torch.randn(v.shape,generator=gen,dtype=s.dtype)*.1
            a=s.softmax(-1);y=a@v;actual=(s+e).softmax(-1)@(v+dv)
            bound=output_envelope(a,e.abs(),dv.norm(dim=-1).unsqueeze(-2),
                v.norm(dim=-1).unsqueeze(-2),y.norm(dim=-1,keepdim=True))
            self.assertTrue(bool(((actual-y).norm(dim=-1)<=bound+1e-12).all()))


    def test_signed_common_residual_is_not_a_reopen_obligation(self):
        from models.x369_rank_fibre import SelectiveRankFibre
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,
            dropout=0.,bias=True,attention_mode="fibre")).double().eval()
        # Repeated fine source with generally nonzero rank complement.
        # All historical score defects are a common translation;
        # the common value defect must be restored, not discarded.
        x=torch.randn(1,1,48,dtype=torch.float64).expand(1,5,48).clone()
        with torch.no_grad():
            ref,_=a(x,use_cache=True);o=SelectiveRankFibre(a,6,1e-6,0.)
            _,p=o.forward(a,x[:,:4],None,True,None)
            y,q=o.forward(a,x[:,4:],p,True,None)
            torch.testing.assert_close(y,ref[:,4:],atol=1e-11,rtol=1e-11)
            self.assertTrue(torch.equal(q.x,x))
            self.assertGreater(float(q.anchor.norm()),0.)
            self.assertEqual(o.receipt()["reopened_head_sites"],2)
            self.assertEqual(o.receipt()["original_head_sites"],10)
            self.assertEqual(o.receipt()["exact_head_fallbacks"],0)


    def test_budgeted_cut_minimum_debt_prefix(self):
        from models.x369_rank_fibre import planned_head_cut
        a=torch.tensor([[[[.1,.2,.3,.4]]]],dtype=torch.float64)
        d=torch.zeros_like(a);e=torch.tensor([[[[1.,1.,1.,0.]]]],dtype=a.dtype)
        v=torch.ones_like(a)
        idx,k=planned_head_cut(a,d,e,v,.11,3)
        self.assertEqual(k.item(),2)
        self.assertEqual(idx.reshape(-1).tolist(),[2,1,0])
        _,k=planned_head_cut(a,d,e,v,.11,1)
        self.assertEqual(k.item(),-1)
        _,k=planned_head_cut(a,d,e,v,.61,0)
        self.assertEqual(k.item(),0)
    def test_budgeted_dc_and_exact_head_fallback(self):
        from models.x369_rank_fibre import BudgetedRankFibre
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,
            dropout=0.,bias=True,attention_mode="fibre")).double().eval()
        for repeated in (True,False):
            x=torch.randn(1,1 if repeated else 5,48,dtype=torch.float64).expand(1,5,48).clone()
            with torch.no_grad():
                ref,_=a(x,use_cache=True)
                o=BudgetedRankFibre(a,6,1e-6 if repeated else 0.,0.)
                _,p=o.forward(a,x[:,:4],None,True,None)
                y,q=o.forward(a,x[:,4:],p,True,None)
                torch.testing.assert_close(y,ref[:,4:],atol=1e-10,rtol=1e-10)
                self.assertTrue(torch.equal(q.x,x))
                self.assertEqual(o.receipt()["reopened_head_sites"],2 if repeated else 10)
                self.assertEqual(o.receipt()["planned_exact_heads"],0 if repeated else 2)


    def test_cold_source_incidence_and_branch_immutability(self):
        from models.x369_rank_fibre import ColdFineSource
        x=torch.arange(24,dtype=torch.float32).reshape(1,6,4)
        old=ColdFineSource(()).append(x[:,:2])
        new=old.append(x[:,2:4]).append(x[:,4:])
        self.assertEqual(len(old.chunks),1)
        torch.testing.assert_close(new.gather(torch.tensor([5,0,3,3]),"cpu"),x[:,[5,0,3,3]])
        torch.testing.assert_close(new.full("cpu"),x)
        with self.assertRaises(ValueError):new.gather(torch.tensor([6]),"cpu")
    def test_budgeted_cold_and_resident_same_source(self):
        from models.x369_rank_fibre import BudgetedRankFibre
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,
            dropout=0.,bias=True,attention_mode="fibre")).double().eval()
        for repeated in (True,False):
            x=torch.randn(1,1 if repeated else 5,48,dtype=torch.float64).expand(1,5,48).clone()
            outs=[]
            with torch.no_grad():
                for cold in (False,True):
                    o=BudgetedRankFibre(a,6,1e-6 if repeated else 0.,0.,cold=cold)
                    _,p=o.forward(a,x[:,:4],None,True,None)
                    y,q=o.forward(a,x[:,4:],p,True,None)
                    outs.append(y)
                    if cold:
                        self.assertTrue(torch.equal(q.x.full("cpu"),x))
                        self.assertEqual(o.receipt()["cold_write_payload_bytes"],x.numel()*x.element_size())
                        self.assertEqual(len(p.x.chunks),1)
                torch.testing.assert_close(outs[0],outs[1],atol=1e-11,rtol=1e-11)


    def test_cold_current_and_known_full_head_reuse(self):
        from models.x369_rank_fibre import BudgetedRankFibre
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,
            dropout=0.,bias=True,attention_mode="fibre")).double().eval()
        x=torch.randn(1,1,48,dtype=torch.float64).expand(1,5,48).clone()
        with torch.no_grad():
            o=BudgetedRankFibre(a,6,1e-6,0.,cold=True,path_policy=(2.,1.))
            _,p=o.forward(a,x[:,:4],None,True,None)
            y,_=o.forward(a,x[:,4:],p,True,None)
            ref,_=a(x,use_cache=True)
            torch.testing.assert_close(y,ref[:,4:],atol=1e-10,rtol=1e-10)
            self.assertEqual(o.receipt()["cold_read_payload_bytes"],0)
            self.assertEqual(o.receipt()["cold_read_calls"],0)
            self.assertEqual(o.receipt()["cold_current_native_head_sites"],2)
            x=torch.randn(1,5,48,dtype=torch.float64)
            o=BudgetedRankFibre(a,6,0.,0.,cold=True,path_policy=(2.,1.))
            _,p=o.forward(a,x[:,:4],None,True,None)
            y,_=o.forward(a,x[:,4:],p,True,None)
            ref,_=a(x,use_cache=True)
            torch.testing.assert_close(y,ref[:,4:],atol=1e-10,rtol=1e-10)
            self.assertEqual(o.receipt()["cold_read_calls"],1)
            self.assertEqual(o.receipt()["cold_read_payload_bytes"],x[:,:4].numel()*x.element_size())
