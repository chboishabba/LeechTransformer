"""Source-written independent process acceptance fixture; no GPU claim."""
import unittest
import torch
from tests.test_x369_geometric_p0 import fixture
from scripts.x369_process_geometric_federation import compare_process
from scripts.x369_geometric_learning import kwargs,task

class ProcessFederationTests(unittest.TestCase):
    def test_full_recurrent_and_block_revisions(self):
        model=fixture().float().eval()
        ids=torch.tensor([[1,2,3,4]])
        owners=[list(range(i,model.cfg.moe_experts,2)) for i in range(2)]
        x,_,attn,mask,p=task(ids,"block",2,41,2)
        q=compare_process(model,x,owners,"cpu",refinement=(ids[:,:p],2,2),
            attention_mask=attn,denoise_mask=mask,refinement_prefix=p,**kwargs(model))
        self.assertTrue(q["exact_source_step_bytes"])
        self.assertTrue(q["exact_histories"])
        self.assertGreater(q["source_step_checks"],0)
        self.assertEqual(len(set(q["worker_pids"])),2)
        self.assertTrue(q["refinement"]["revision_trace_equal"])
        self.assertFalse(q["durable_rpc_commit"])


    def test_nonpersistent_contract_bound(self):
        from scripts.x369_process_geometric_federation import source_revision,owner_revision
        from scripts.x369_source_acceptance import model_digest
        m=fixture().float().eval();core=m.blocks[0].moe
        before=model_digest(m);s=source_revision(m);o=owner_revision(core)
        core.history_cap=3.0 if core.history_cap!=3.0 else 4.0
        self.assertEqual(before,model_digest(m))
        self.assertNotEqual(s,source_revision(m))
        self.assertNotEqual(o,owner_revision(core))


    def test_process_owner_proposal_and_source_rollback(self):
        from scripts.x369_process_owner_learning import process_owned_step
        from scripts.x369_geometric_learning import forward
        m=fixture().float().eval();pr=task(torch.tensor([[1,2,3,4]]),"block",2,41,2)
        before={k:v.clone() for k,v in m.state_dict().items()}
        q=process_owned_step(m,pr,[[0],[1]],0,2,.001)
        self.assertEqual(q["backward_calls"],0)
        self.assertLessEqual(q["objective_after"],q["objective_before"])
        self.assertEqual(q["objective_after"],float(forward(m,pr)[0]))
        self.assertTrue(q["outer_checkpoint_receipt_required"])
        self.assertFalse(q["worker_commit"])
        name="blocks.0.moe."+q["parameter"]
        for k,v in m.state_dict().items():
            if k!=name or not q["worker_proposal_accepted"]:self.assertTrue(torch.equal(before[k],v),k)


    def test_source_checkpoint_orphan_and_no_overwrite(self):
        import tempfile
        from pathlib import Path
        from scripts.x369_process_owner_learning import durable_checkpoint,durable_receipt
        from scripts.x369_geometric_p0 import chain
        from scripts.gfx803_moe_gpu_gate import file_sha256
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);reg=dict(schedule=[1],method="process_federated",
                initial_model_sha256="old",initial_source_revision="parent")
            mp=root/"registration.json";durable_receipt(mp,reg)
            cp=root/"step_000001.pt";durable_checkpoint(cp,dict(value=1))
            with self.assertRaises(ValueError):chain(root,reg)
            with self.assertRaises(FileExistsError):durable_checkpoint(cp,dict(value=2))
            rp=root/"receipt_000001.json"
            q=dict(registration_sha256=file_sha256(mp),start_step=0,step=1,trace=[{}],
                checkpoint_sha256=file_sha256(cp),before_model_sha256="old",
                model_sha256="new",before_source_revision="parent",source_revision="child")
            durable_receipt(rp,q)
            self.assertEqual(chain(root,reg),(1,q))
            with self.assertRaises(FileExistsError):durable_receipt(rp,dict(q,source_revision="other"))
