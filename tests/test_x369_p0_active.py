"""Small source-contract fixtures; not native gfx803 acceptance."""
import dataclasses,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from models.model import LeechGPT,LeechConfig
from scripts.x369_p0_active import (load_model,initialise,mode_contract,gradient_policy,
                                    evaluate,generate,read_chain,schedule)

def source(geometry="c2_invariant",shared=False):
    return LeechGPT(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,
        block_size=8,dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,
        moe_guarded_ffn=True,moe_route_geometry=geometry,moe_shared_e8_history=shared))

def spec(mode="student",scope="all_active"):
    return dict(seed=41,initialization="warm",lambda_geo=.01,mode=mode,train_scope=scope)

class ActiveP0(unittest.TestCase):
    def test_branch_and_strict_checkpoint(self):
        m=source()
        with self.assertRaisesRegex(ValueError,"zero/invalid"):mode_contract(m,"deployed")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"m.pt"
            torch.save(dict(model_state_dict=m.state_dict(),config=dataclasses.asdict(m.cfg)),p)
            m=load_model(p)
        m,c=initialise(m,spec());self.assertTrue(c["forward_kwargs"]["student_only"])
        self.assertFalse(m.blocks[0].moe.orientation.bias.requires_grad)
        self.assertFalse(m.blocks[0].quality_gate.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in m.blocks[0].ffn.parameters()))
        x=torch.tensor([[1,2,3]])
        m.eval()
        with torch.no_grad():
            a=m(x,**c["forward_kwargs"])[0];b=m(x)[0]
        self.assertFalse(torch.equal(a,b))
        with torch.no_grad():m.blocks[0].quality_gate.fill_(1.)
        self.assertFalse(mode_contract(m,"deployed")["forward_kwargs"]["student_only"])
    def test_active_gradient_and_eval(self):
        for g,shared in (("c2c3_wave",False),("punctured9_wave_matched",False),
                         ("e8_root_invariant",True)):
            m,c=initialise(source(g,shared),spec());m.train()
            ids=torch.tensor([[1,2,3,4]])
            loss=m(ids[:,:-1].contiguous(),targets=ids[:,1:].contiguous(),
                   **c["forward_kwargs"])[2]
            loss.backward()
            self.assertGreater(gradient_policy(m)["nonzero_moe_total"],0)
            r=evaluate(m,np.array([[1,2,3,4]]),1,c["forward_kwargs"],"cpu")
            self.assertEqual(r["target_tokens"],3)
            self.assertEqual(sum(r["route_probes"]["0"]["counts"]),8)
            self.assertGreater(r["perplexity"],0)
    def test_frozen_scope(self):
        m,c=initialise(source(),spec(scope="moe_only"))
        self.assertTrue(all(".moe." in n for n,p in m.named_parameters() if p.requires_grad))
    def test_missing_checkpoint(self):
        s=dict(steps=5,chunk_steps=2)
        self.assertEqual(schedule(s),[2,4,5])
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);self.assertEqual(read_chain(d,s,{}),(0,None))
            (d/"dense_step_000002.pt").touch()
            with self.assertRaisesRegex(ValueError,"orphan"):read_chain(d,s,{})

    def test_original_trainer_active_resume(self):
        import copy
        from scripts.train_lila_dense_gpu_smoke import (train,same_tree,
            _optimizer_state_compatible,_restore_rng)
        from tests.test_train_lila_dense_gpu_smoke import args_for
        m,c=initialise(source(),spec(scope="moe_only"))
        m.cfg.dropout=0.
        rows=np.array([[1,2,3,4],[4,3,2,1]],dtype=np.int64)
        def optimizer(model):
            return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4)
        kw=dict(device="cpu",forward_kwargs=c["forward_kwargs"],gradient_policy=gradient_policy)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);full=copy.deepcopy(m);part=copy.deepcopy(m)
            fo=optimizer(full);po=optimizer(part)
            torch.manual_seed(901)
            whole=train(full,rows,args_for(root/"full"),optimizer=fo,**kw)
            torch.manual_seed(901)
            train(part,rows,args_for(root/"part",stop=2),optimizer=po,**kw)
            q=torch.load(root/"part"/"dense_step_000002.pt",weights_only=True,map_location="cpu")
            resumed=copy.deepcopy(m);resumed.load_state_dict(q["model_state_dict"],strict=True)
            ro=optimizer(resumed);_optimizer_state_compatible(ro,q["optimizer_state_dict"]);_restore_rng(q["rng_state"])
            result=train(resumed,rows,args_for(root/"resume"),optimizer=ro,previous=q,**kw)
            self.assertTrue(same_tree(full.state_dict(),resumed.state_dict()))
            self.assertTrue(same_tree(fo.state_dict(),ro.state_dict()))
            self.assertEqual([v["train_loss_nats"] for v in whole["trace"]],
                             [v["train_loss_nats"] for v in result["trace"]])
            self.assertTrue(result["resume_verified"])
