import unittest
import torch
from models.model import LeechConfig,LeechGPT
from scripts.x369_geometric_learning import kwargs
from scripts.x369_p0_cache_probe import stream_generate,generate

class StreamMemory(unittest.TestCase):
    def test_original_cache_and_variable_clock(self):
        torch.manual_seed(43)
        c=LeechConfig(vocab_size=16,d_model=24,n_layers=1,n_heads=4,block_size=8,
            dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_route_geometry="c2_c3_residual")
        m=LeechGPT(c).eval()
        with torch.no_grad():
            q=stream_generate(m,[1,2,3],3,-1,kwargs(m),"cpu",8)
            a=generate(m,[1,2,3],3,-1,kwargs(m),"cpu",True)
            self.assertEqual(q["ids"],a["ids"])
            for retain in (True,False):
                q=stream_generate(m,[1,2,3,4,5,6,7],4,-1,kwargs(m),"cpu",3,retain)
                self.assertEqual(q["consumed_tokens"],10)
                self.assertEqual(q["segment_reset_times"],[3,6,9])
                self.assertEqual(sum(q["source_chunk_lengths"]),10)
                self.assertEqual(q["unconsumed_generated_suffix"],1)
                self.assertFalse(q["full_context_equivalence_claimed"])


    def test_segmented_teacher_forced_target_coverage(self):
        from scripts.x369_p0_cache_probe import stream_language_value
        from scripts.x369_geometric_learning import task,forward
        c=LeechConfig(vocab_size=16,d_model=24,n_layers=1,n_heads=4,block_size=8,
            dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_route_geometry="c2_c3_residual")
        m=LeechGPT(c).eval()
        pr=task(torch.tensor([[1,2,3,4,5,6,7]]),"ar",0,1,1)
        with torch.no_grad():
            a=stream_language_value(m,pr,8)
            b=forward(m,pr)
            self.assertEqual(a[2],b[2]);torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(a[1],b[1])
            for retain in (False,True):
                q=stream_language_value(m,pr,2,retain)
                self.assertEqual(q[2],6);self.assertTrue(torch.isfinite(q[0]))
