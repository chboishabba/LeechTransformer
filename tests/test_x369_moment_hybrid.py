import tempfile,unittest
from pathlib import Path
import torch
from models.model import LeechConfig,LeechGPT
from scripts.x369_geometric_learning import kwargs,task
from scripts.x369_p0_cache_probe import stream_generate,stream_language_value
from scripts.x369_moment_hybrid import attach_hybrid,reopen_fibre
from scripts.x369_kv_segment_codec import bytes_of

class HybridMoment(unittest.TestCase):
    def test_actual_disk_and_memory_same_policy(self):
        torch.manual_seed(43)
        m=LeechGPT(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_route_geometry="c2_c3_residual",attention_mode="moment369")).eval()
        cfg=dict(catalog=2,mix=.25,temperature=1.)
        with tempfile.TemporaryDirectory() as d,torch.no_grad():
            root=Path(d)/"fine"
            with attach_hybrid(m,cfg,root,{"fixture":43}) as owners:
                a=stream_generate(m,[1,2,3,4,5,6,7],4,-1,kwargs(m),"cpu",3,retain_attention=True,fine_owners=owners)
                e=owners[0].catalog[-1];raw=reopen_fibre(e.path,e.identity,e.digest,"cpu")
                self.assertEqual(raw.shape[1],e.count)
                self.assertLessEqual(len(owners[0].catalog),2)
            with attach_hybrid(m,cfg) as owners:
                b=stream_generate(m,[1,2,3,4,5,6,7],4,-1,kwargs(m),"cpu",3,retain_attention=True,fine_owners=owners)
                self.assertEqual(bytes_of(raw),bytes_of(owners[0].catalog[-1].raw))
            self.assertEqual(a["ids"],b["ids"])
            self.assertEqual(a["moment_history_tokens"],[10])
            self.assertGreater(a["fine_retrieval"][0]["retrieved_queries"],0)
            self.assertGreater(a["fine_retrieval"][0]["reopened_segments"],0)
            pr=task(torch.tensor([[1,2,3,4,5,6,7]]),"ar",0,43,1)
            v,ce,n=stream_language_value(m,pr,3,True,True,cfg)
            self.assertEqual(n,6);self.assertTrue(torch.isfinite(v))
