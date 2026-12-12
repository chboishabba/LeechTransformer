import unittest
import torch
from tests.test_x369_geometric_p0 import fixture
from scripts.x369_geometric_learning import task
from scripts.x369_unified_source_replay import replay_codec,audit_unified,same
from scripts.federated_joint_state_quotient import unpack_joint_selected

class UnifiedSourceReplay(unittest.TestCase):
    def test_all_history_bytes_and_local_baseline(self):
        x=torch.zeros(2,24);x[0,0]=-0.
        h=torch.stack((x,-x,torch.ones_like(x)),1)
        a,b,prior,q=replay_codec(x,h,"model",dict(site=0))
        self.assertTrue(same(x,a));self.assertTrue(same(h,b))
        self.assertLessEqual(q["packed_packet_bytes"],q["raw_packet_bytes"])
        h[:,2,0]=2.
        a,b,_,q=replay_codec(x,h,"model",dict(site=1),prior)
        self.assertTrue(same(h,b));self.assertEqual(q["all_experts"],3)
        self.assertLessEqual(q["packed_packet_bytes"],q["raw_packet_bytes"])

    def test_actual_ar_and_block_replay(self):
        m=fixture().float().eval();ids=torch.tensor([[1,2,3,4]])
        for obj in ("ar","block"):
            pr=task(ids,obj,2,41,2)
            q=audit_unified(m,pr,refinement=(ids[:,:2],2,2) if obj=="block" else None)
            self.assertTrue(q["all_visited_source_steps_exact"])
            self.assertTrue(q["full_rollout_exact"])
            self.assertLessEqual(q["packed_packet_bytes"],q["raw_packet_bytes"])
            self.assertTrue(all("step" not in b.moe.__dict__ for b in m.blocks))

    def test_untrusted_layout_before_allocation(self):
        import json,struct
        m=dict(version=1,consumer="execute_selected",model="m",history="h",
            selected=[0],expert_count=1,itemsize=4,block_width=24,component_bytes=2**50)
        raw=json.dumps(m).encode();packet=b"JQ1!"+struct.pack("<I",len(raw))+raw
        with self.assertRaises(ValueError):
            unpack_joint_selected(packet,expected_model="m",expected_history="h",expected_selected=(0,))


    def test_delayed_actual_source_separator_receipt(self):
        from models.model import LeechConfig,LeechGPT
        from scripts.x369_unified_source_replay import antipodal_future_probe
        cfg=LeechConfig(vocab_size=16,d_model=384,n_layers=1,n_heads=8,block_size=8,
            dropout=0.,lambda_geo=.01,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_even_width=12,moe_guarded_ffn=True,moe_deployed_parity=True,
            moe_route_geometry="c2_c3_residual",moe_hyperfabric_residual="e8")
        m=LeechGPT(cfg).float().eval();x=torch.ones(1,384);h=torch.ones(1,2,384)
        q=antipodal_future_probe(m.blocks[0].moe.step,x,h)
        self.assertEqual(q["word"],["zero","observed_activation"])
        self.assertTrue(q["initial_chart_equal"])
        self.assertEqual(len(q["observations"]),2)
        self.assertFalse(q["universal_sufficiency_claimed"])
        self.assertEqual(bytes.fromhex(q["left_history_fp32_hex"]),h.numpy().tobytes())
