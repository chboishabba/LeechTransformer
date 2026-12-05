"""Small CPU source contracts, not native performance acceptance."""
import unittest
import torch
from models.model import LeechConfig,LeechGPT
from scripts.x369_geometric_p0 import transplant
from scripts.x369_geometric_learning import (
    task,forward,prefix_state,suffix_hidden,head_credit,geometric_step,refine,kwargs,
    committed_prefix,candidate_logits,final_affine_step)
from scripts.x369_local_geometric_federation import compare

def fixture():
    torch.manual_seed(41)
    cfg=LeechConfig(vocab_size=16,d_model=24,n_layers=2,n_heads=1,block_size=8,
        dropout=0.,lambda_geo=.01,moe_experts=2,moe_top_k=2,moe_expert_width=12,
        moe_guarded_ffn=True,moe_deployed_parity=True,moe_route_geometry="c2_invariant")
    source=LeechGPT(cfg).eval()
    return transplant(source,"c2_c3_residual",torch.tensor([[1,2,3]]),"cpu")[0]

class GeometricP0(unittest.TestCase):
    def test_prefix_and_head(self):
        m=fixture();ids=torch.tensor([[1,2,3,4]])
        for kind in ("ar","block"):
            pr=task(ids,kind,2,41,3);x,y,attn,mask,p=pr
            z,h,_,_=m(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=p,**kwargs(m))
            for i in range(3):
                q=suffix_hidden(m,pr,i,prefix_state(m,pr,i))
                torch.testing.assert_close(q,h,rtol=0,atol=0)
            g=head_credit(m,h,y,mask)
            ce=torch.nn.functional.cross_entropy(z.flatten(0,1) if mask is None else z[mask],
                y.flatten() if mask is None else y[mask])
            grad=torch.autograd.grad(ce,m.head.weight)[0]
            torch.testing.assert_close(g,grad,atol=1e-6,rtol=1e-5)
    def test_mask_and_branch(self):
        m=fixture();ids=torch.tensor([[1,2,3,4,5]])
        x,y,a,mask,p=task(ids,"block",2,41,1)
        self.assertTrue(bool(mask[:,2:].all()))
        with torch.no_grad():
            q=m(x,attention_mask=a,denoise_mask=mask,refinement_prefix=p,
                return_expert_histories=True,**kwargs(m))
            alternate=x.masked_fill(mask,9)
            r=m(alternate,attention_mask=a,denoise_mask=mask,refinement_prefix=p,
                return_expert_histories=True,**kwargs(m))
            self.assertTrue(torch.equal(q[0],r[0]))
            base=m(ids[:,:2],return_expert_histories=True,**kwargs(m))
            for h,k in zip(q[4],base[4]):torch.testing.assert_close(h,k,atol=1e-5,rtol=1e-5)
        tokens,trace=refine(m,ids[:,:2],3,2)
        self.assertEqual(tokens.shape,(1,3));self.assertEqual(trace[-1]["remaining"],0)
        self.assertEqual(sum(t["committed"] for t in trace),3)
    def test_no_ad_update(self):
        m=fixture();pr=task(torch.tensor([[1,2,3,4]]),"ar",2,41,3)
        q=geometric_step(m,pr,1,3e-5,.001)
        self.assertEqual(q["backward_calls"],0)
        self.assertEqual(q["parameter"],"moe.c3_residual_weight")
        self.assertLessEqual(q["objective_after"],q["objective_before"]+1e-6)
        self.assertTrue(all(p.grad is None for p in m.parameters()))
    def test_federated_round(self):
        m=fixture();ids=torch.tensor([[1,2,3,4]])
        x,_,a,mask,p=task(ids,"block",2,41,2)
        q=compare(m,x,[[0],[1]],"cpu",refinement=(ids[:,:2],2,2),
            attention_mask=a,denoise_mask=mask,refinement_prefix=p,**kwargs(m))
        self.assertLessEqual(q["logit_max_error"],1e-5)
        self.assertTrue(q["same_argmax"])
        self.assertTrue(q["refinement"]["exact_tokens"])
        self.assertTrue(all("step" not in b.moe.__dict__ for b in m.blocks))
        self.assertEqual(len(q["abba_seconds"][0]),2)
        self.assertEqual(len(q["abba_seconds"][1]),2)

    def test_committed_prefix_cache(self):
        m=fixture();ids=torch.tensor([[1,2,3,4,5]])
        x,_,attn,mask,p=task(ids,"block",2,41,1)
        ctx=committed_prefix(m,ids[:,:p])
        before=[h.clone() for h in ctx[1]]
        full=m(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=p,**kwargs(m))[0][:,p:]
        actual=candidate_logits(m,x[:,p:],mask[:,p:],ctx)
        torch.testing.assert_close(actual,full,atol=1e-5,rtol=1e-5)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,ctx[1])))
        full,ft=refine(m,ids[:,:p],3,2)
        cached,ct=refine(m,ids[:,:p],3,2,cached=True)
        self.assertTrue(torch.equal(full,cached));self.assertEqual(ft,ct)

    def test_final_affine_acceptance(self):
        m=fixture();ids=torch.tensor([[1,2,3,4]])
        for kind in ("ar","block"):
            pr=task(ids,kind,2,41,3)
            q=final_affine_step(m,pr,3e-5)
            self.assertEqual(q["backward_calls"],0)
            self.assertLessEqual(q["objective_after"],q["objective_before"])
            self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_owner_local_training_join(self):
        from scripts.x369_local_geometric_federation import Partition,owned_step
        m=fixture();layer=len(m.blocks)-1
        part=Partition(m.blocks[layer].moe,[[0],[1]],"cpu")
        pr=task(torch.tensor([[1,2,3,4]]),"block",2,41,2)
        q=owned_step(m,pr,part,layer,1,.001)
        self.assertLessEqual(q["objective_after"],q["objective_before"])
        self.assertEqual(q["backward_calls"],0)
        src=dict(part.source.named_parameters())[q["parameter"]]
        dst=dict(part.workers[q["owner"]].named_parameters())[q["parameter"]]
        self.assertTrue(torch.equal(src,dst))

    def test_final_route_credit(self):
        from scripts.x369_geometric_learning import final_route_observe,final_route_credit,final_route_step
        m=fixture();ids=torch.tensor([[1,2,3,4],[4,3,2,1]])
        for kind in ("ar","block"):
            pr=task(ids,kind,2,41,3)
            h=prefix_state(m,pr,len(m.blocks)-1)
            obs=final_route_observe(m,pr,h)
            credit=final_route_credit(m,pr,obs)
            x,y,a,mask,p=pr
            z=m(x,attention_mask=a,denoise_mask=mask,refinement_prefix=p,**kwargs(m))[0]
            ce=torch.nn.functional.cross_entropy(z.flatten(0,1) if mask is None else z[mask],
                y.flatten() if mask is None else y[mask])
            w=m.blocks[-1].moe.c3_residual_weight
            expected=torch.autograd.grad(ce,w)[0]
            torch.testing.assert_close(credit,expected,atol=2e-6,rtol=1e-4)
            q=final_route_step(m,pr,3e-5)
            self.assertLessEqual(q["objective_after"],q["objective_before"])
            if q["route_accepted"]:self.assertTrue(q["route_cell_retained"])
            self.assertFalse(hasattr(m.blocks[-1].moe,"_selected_credit_observer"))

    def test_retained_selected_values(self):
        from scripts.x369_geometric_learning import final_route_observe,final_route_step
        m=fixture();ids=torch.tensor([[1,2,3,4],[4,3,2,1]])
        for kind in ("ar","block"):
            pr=task(ids,kind,2,41,3)
            j=len(m.blocks)-1
            h=prefix_state(m,pr,j)
            base=final_route_observe(m,pr,h)
            # The retained replay must not call the expert/transition modules.
            def forbidden(*_):
                raise AssertionError("retained replay executed an expert")
            hooks=[module.register_forward_pre_hook(forbidden)
                   for module in list(m.blocks[-1].moe.experts)+list(m.blocks[-1].moe.transitions)]
            try:replay=final_route_observe(m,pr,h,retained=base[5])
            finally:
                for hook in hooks:hook.remove()
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(base[:4],replay[:4])))
            q=final_route_step(m,pr,3e-5,.001)
            self.assertTrue(q["retained_baseline_exact"])
            self.assertLessEqual(q["objective_after"],q["objective_before"])
            self.assertLessEqual(q["full_expert_suffix_calls"],2)
            self.assertEqual(q["backward_calls"],0)
            if q["route_accepted"]:
                self.assertTrue(q["full_source_replay"])
                self.assertGreater(q["route_parameter_delta_norm"],0)

    def test_retained_entire_final_block(self):
        from scripts.x369_geometric_learning import route_boundary,route_reweight,RouteCellChanged
        m=fixture();ids=torch.tensor([[1,2,3,4],[4,3,2,1]])
        for kind in ("ar","block"):
            pr=task(ids,kind,2,41,3)
            j=len(m.blocks)-1;h=prefix_state(m,pr,j)
            ctx=route_boundary(m,pr,h);base=ctx[0]
            b=m.blocks[-1]
            def forbidden(*_):raise AssertionError("retained block replay recomputed invariant operator")
            modules=[b.attn,b.ln1,b.ln2]+list(b.moe.experts)+list(b.moe.transitions)
            if b.even_student is not None:modules.append(b.even_student)
            hooks=[mod.register_forward_pre_hook(forbidden) for mod in modules]
            try:replay=route_reweight(m,pr,ctx)
            finally:
                for hook in hooks:hook.remove()
            self.assertTrue(all(torch.equal(a,c) for a,c in zip(base[:4],replay[:4])))
            original=b.moe.select_source_experts
            def swapped(x,h):
                i,w=original(x,h)
                return i.flip(-1),w.flip(-1)
            b.moe.select_source_experts=swapped
            try:
                with self.assertRaises(RouteCellChanged):route_reweight(m,pr,ctx)
            finally:delattr(b.moe,"select_source_experts")

    def test_total_objective_route_credit(self):
        from scripts.x369_geometric_learning import final_route_observe,final_route_credit,resonance_credit
        m=fixture();m.cfg.lambda_geo=.01
        ids=torch.tensor([[1,2,3,4],[4,3,2,1]])
        for kind in ("ar","block"):
            pr=task(ids,kind,2,41,3)
            j=len(m.blocks)-1;h=prefix_state(m,pr,j)
            obs=final_route_observe(m,pr,h)
            actual=final_route_credit(m,pr,obs,include_resonance=True)
            objective,_,_=forward(m,pr)
            expected=torch.autograd.grad(objective,m.blocks[-1].moe.c3_residual_weight)[0]
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=1e-4)
        h=torch.randn(1,3,m.cfg.d_model,requires_grad=True)
        expected=torch.autograd.grad(m.resonance_loss_fn(h),h)[0]
        torch.testing.assert_close(resonance_credit(m,h),expected,atol=2e-6,rtol=1e-4)
