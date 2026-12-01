import unittest,tempfile,json,hashlib
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_paired_learning import admit_pair_data
class PairedLearning(unittest.TestCase):
    def test_independent_targets_and_split(self):
        def member(i,ev):return dict(ids=[i],target=i,evidence_ref=ev)
        def case(i,split):
            return dict(id=str(i),group=str(i),split=split,before=member(i,"a"+str(i)),
                after=member(i+1,"b"+str(i)),interaction=member(i+2,"c"+str(i)),action="none",action_evidence_ref=None)
        m=dict(schema="x369.paired.v1",tokenizer_sha256="token",cases=[case(1,"train"),case(4,"development")])
        model=SimpleNamespace(cfg=SimpleNamespace(block_size=8,vocab_size=16))
        with tempfile.TemporaryDirectory() as d:
            def admit():
                raw=json.dumps(m).encode();Path(d,"pairs.json").write_bytes(raw)
                return admit_pair_data(dict(tokenizer=dict(sha256="token"),paired_training=dict(path="pairs.json",
                    sha256=hashlib.sha256(raw).hexdigest(),weight=1.,geometry_weight=0.)),d,model)
            self.assertEqual(len(admit()["rows"]["train"]),1)
            m["cases"][0]["interaction"]["evidence_ref"]="a1"
            with self.assertRaises(ValueError):admit()
            m["cases"][0]["interaction"]["evidence_ref"]="c1"
            m["cases"][1]["before"]["ids"]=[1]
            with self.assertRaises(ValueError):admit()


    def test_family_case_coverage(self):
        for families in range(1,13):
            for cases in range(1,13):
                seen={(v%families,(v//families+v%families)%cases) for v in range(families*cases)}
                self.assertEqual(len(seen),families*cases)


    def test_actual_joint_objective_replay(self):
        import torch
        from models.model import LeechConfig,LeechGPT
        from scripts.x369_geometric_learning import task
        from scripts.x369_paired_learning import paired_step
        cfg=LeechConfig(vocab_size=16,d_model=24,n_layers=1,n_heads=4,block_size=8,
            dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_route_geometry="c2_c3_residual")
        m=LeechGPT(cfg).eval()
        def member(i):return dict(ids=[i,2],target=i,evidence_ref=str(i))
        case=dict(id="fixture",group="g",before=member(3),after=member(4),interaction=member(5),
            action="none",action_evidence_ref=None)
        data=dict(rows={"train":[case]},config=dict(weight=1.,geometry_weight=1.),sha256="fixture")
        pr=task(torch.tensor([[1,2,3,4]]),"ar",0,1,1)
        q=paired_step(m,pr,data,0,.001)
        self.assertLessEqual(q["objective_after"],q["objective_before"])
        self.assertEqual(q["target_tokens"],6)
        self.assertEqual(q["objective_components_before"]["licensed_action_count"],0)
        self.assertTrue(q["interaction_independent"])
        self.assertEqual(q["backward_calls"],0)
