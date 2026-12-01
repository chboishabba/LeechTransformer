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
