import unittest
import torch
from models.model import LeechAttention,LeechConfig
from models.x369_fibre_attention import FibreState,MomentState,phi369,length,state_bytes

class FibreAttention(unittest.TestCase):
    def test_direct_actual_metric_bias_and_mask(self):
        torch.manual_seed(43)
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,bias=True,dropout=0.)).double().eval()
        x=torch.randn(2,6,48,dtype=torch.float64)
        for mask in (None,torch.ones(6,6,dtype=torch.bool)):
            a.attention_mode="kv";ref=a(x,attention_mask=mask)[0]
            a.attention_mode="fibre";y,_=a(x,attention_mask=mask)
            torch.testing.assert_close(y,ref,atol=1e-12,rtol=1e-12)
        a.attention_mode="fibre";_,p=a(x[:,:3],use_cache=True)
        self.assertIsInstance(p,FibreState)
        y,q=a(x[:,3:],past_kv=p,use_cache=True)
        self.assertEqual(length(q),6);self.assertEqual(state_bytes(q),x.numel()*x.element_size())
        torch.testing.assert_close(y,a(x)[0][:,3:],atol=1e-12,rtol=1e-12)
        self.assertEqual(length(p),3)
    def test_moment_kernel_and_cached_block(self):
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,dropout=0.,attention_mode="moment369")).eval()
        x=torch.randn(2,6,48)
        q=phi369(torch.randn(3,24));k=phi369(torch.randn(4,24))
        self.assertGreaterEqual(float((q@k.T).min()),.74999)
        full=a(x)[0];_,p=a(x[:,:3],use_cache=True)
        y,z=a(x[:,3:],past_kv=p,use_cache=True)
        self.assertIsInstance(z,MomentState)
        self.assertEqual(length(z),6);self.assertEqual(state_bytes(p),state_bytes(z))
        torch.testing.assert_close(y,full[:,3:],atol=2e-6,rtol=2e-5)
        # Cached candidate branch must not mutate the prefix.
        mask=torch.ones(3,6,dtype=torch.bool)
        candidate,_=a(x[:,3:],past_kv=p,use_cache=True,attention_mask=mask)
        fullmask=torch.tril(torch.ones(6,6,dtype=torch.bool));fullmask[3:]=True
        torch.testing.assert_close(candidate,a(x,attention_mask=fullmask)[0][:,3:],atol=2e-6,rtol=2e-5)
        self.assertEqual(length(p),3)
        mask[:,0]=False
        with self.assertRaises(ValueError):a(x[:,3:],past_kv=p,use_cache=True,attention_mask=mask)


    def test_moment_independent_clock_and_cross_segment(self):
        from models.x369_fibre_attention import rollover
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,dropout=0.,attention_mode="moment369")).eval()
        x=torch.randn(1,6,48)
        _,p=a(x[:,:3],use_cache=True)
        rolled=rollover(p)
        self.assertEqual(length(rolled),0)
        self.assertEqual(rolled.total,3)
        y,z=a(x[:,3:],past_kv=rolled,use_cache=True)
        self.assertEqual(length(z),3)
        self.assertEqual(z.total,6)
        self.assertEqual(state_bytes(z),state_bytes(p))
        torch.testing.assert_close(y,a(x)[0][:,3:],atol=2e-6,rtol=2e-5)
        self.assertIs(rolled.mass,p.mass)
        self.assertIs(rolled.mixed,p.mixed)


    def test_tree_coarse_exact_identical_fibre_and_refinement(self):
        from models.x369_fibre_tree import FibreTree
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=48,n_heads=2,n_layers=1,block_size=8,dropout=0.,attention_mode="fibre")).eval()
        x=torch.randn(1,1,48).expand(1,4,48).clone()
        with torch.no_grad():
            y=torch.randn(1,1,48)
            ref,p=a(x,use_cache=True)
            target,_=a(y,past_kv=p,use_cache=True)
            o=FibreTree(4,0.)
            _,p=o.forward(a,x,None,None)
            out,q=o.forward(a,y,p,None)
            torch.testing.assert_close(out,target,atol=2e-6,rtol=2e-5)
            self.assertEqual(o.receipt()["active_sites"],2)
            self.assertEqual(q.length,5);self.assertEqual(p.length,4)
            # Distinct blocks must refine at zero tolerance.
            o=FibreTree(4,0.);_,p=o.forward(a,torch.randn_like(x),None,None)
            out,q=o.forward(a,y,p,None)
            self.assertEqual(o.receipt()["refined_tokens"],5)


    def test_signed2_feature_range_and_state_binding(self):
        from models.x369_fibre_attention import phi_signed2
        x=torch.randn(6,24)
        y=phi_signed2(x)
        self.assertEqual(y.shape[-1],49)
        k=y@phi_signed2(-x).T
        self.assertGreaterEqual(float(k.min()),1/32-1e-6)
        self.assertLessEqual(float(k.max()),33/32+1e-6)
        torch.testing.assert_close(y@y.T,phi_signed2(-x)@phi_signed2(-x).T)
        a=LeechAttention(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,attention_mode="moment369",moment_feature="signed2")).eval()
        z=torch.randn(1,4,24)
        with torch.no_grad():
            _,p=a(z[:,:2],use_cache=True)
            self.assertEqual(p.mass.shape[-1],49)
            y,_=a(z[:,2:],past_kv=p,use_cache=True)
            torch.testing.assert_close(y,a(z)[0][:,2:],atol=2e-6,rtol=2e-5)
            a.moment_feature="369"
            with self.assertRaises(ValueError):a(z[:,2:],past_kv=p,use_cache=True)


    def test_tied_head_proposal_reopens_complete_source(self):
        from models.model import LeechGPT
        from scripts.x369_geometric_learning import task,geometric_step
        m=LeechGPT(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,tie_weights=True,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_route_geometry="c2_c3_residual",attention_mode="fibre")).eval()
        # Historical LeechGPT does not implement cfg.tie_weights as an
        # alias. Test the actual storage-sharing contract, without
        # changing existing checkpoints or silently tying their weights.
        m.head.weight=m.tok_emb.weight
        pr=task(torch.tensor([[1,2,3,4,5]]),"ar",0,43,1)
        with torch.no_grad():q=geometric_step(m,pr,2,.001,.001)
        self.assertTrue(q["tied_readout_full_source_proposal"])
        self.assertLessEqual(q["objective_after"],q["objective_before"])


class CausalMomentScan(unittest.TestCase):
    def test_dense_reference_chunks_prefix_and_gradients(self):
        from models.x369_fibre_attention import causal_moment_scan
        torch.manual_seed(93)
        for total in (0,5):
            for chunk in (1,2,7):
                q=torch.rand(2,3,7,4,dtype=torch.float64,requires_grad=True)
                k=torch.rand(2,3,total+7,4,dtype=torch.float64,requires_grad=True)
                v=torch.randn(2,3,total+7,6,dtype=torch.float64,requires_grad=True)
                past_k=k[...,:total,:];past_v=v[...,:total,:]
                pm=past_k.mean(-2) if total else None
                pv=(past_k.transpose(-2,-1)@past_v)/total if total else None
                num,den=causal_moment_scan(q,k[...,total:,:],v[...,total:,:],pm,pv,total,chunk=chunk)
                y=num/den
                allowed=torch.arange(total+7)[None,:]<=total+torch.arange(7)[:,None]
                w=(q@k.transpose(-2,-1)).masked_fill(~allowed,0.)
                ref=(w@v)/w.sum(-1,keepdim=True)
                torch.testing.assert_close(y,ref,rtol=1e-12,atol=1e-12)
                a=torch.autograd.grad(y.square().sum(),(q,k,v),retain_graph=True)
                b=torch.autograd.grad(ref.square().sum(),(q,k,v))
                for x,z in zip(a,b):torch.testing.assert_close(x,z,rtol=1e-11,atol=1e-11)
