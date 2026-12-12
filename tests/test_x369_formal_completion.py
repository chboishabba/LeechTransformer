import json
from pathlib import Path
import tempfile
import unittest
from scripts.x369_corpus_admission import digest
from scripts.x369_formal_completion import make_tasks,candidate_source,canonical

class Completion(unittest.TestCase):
    def test_seeded_and_exact(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);raw="proof αβγδε end".encode();(root/"a").write_bytes(raw)
            a=dict(id="a",family="lean",revision="r",lineage="l",group="g",split="heldout",
                   path="a",sha256=digest(raw),parents=[],reviewed=True)
            m=canonical(dict(schema="x369.corpus.v1",assets=[a]))
            v=dict(id="task",asset="a",start=6,end=len(raw)-4,
                   span_sha256=digest("αβγδε".encode()),mode="random-span",chars=2)
            s=canonical(dict(schema="x369.mask-selections.v1",manifest_sha256=digest(m),selections=[v]))
            p,k=make_tasks(root,m,s,41)
            self.assertEqual((p,k),make_tasks(root,m,s,41))
            t,r=p["tasks"][0],k["references"][0]
            self.assertNotIn("target",t)
            self.assertEqual(len(r["target"]),2)
            b,result=candidate_source(t,r,r["target"])
            self.assertEqual(b,raw)
            self.assertTrue(result["exact_match"])
            self.assertFalse(result["kernel_acceptance"])
            b,result=candidate_source(t,r,"different")
            self.assertFalse(result["exact_match"])
            self.assertFalse(result["kernel_acceptance"])
            t["prefix"]+="x"
            with self.assertRaisesRegex(ValueError,"mismatch"):candidate_source(t,r,"x")
