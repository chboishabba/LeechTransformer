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
