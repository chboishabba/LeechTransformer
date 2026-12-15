import json
from pathlib import Path
import tempfile
import unittest
from scripts.x369_corpus_union import combine
from scripts.x369_corpus_admission import digest

class CorpusUnion(unittest.TestCase):
    def test_global_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def batch(name, family, split, group):
                d = root / name
                d.mkdir(exist_ok=True)
                raw = name.encode()
                (d / "blob").write_bytes(raw)
                a = dict(id=name, family=family, revision=name, lineage=name,
                         group=group, split=split, path="blob", sha256=digest(raw),
                         parents=[], reviewed=True)
                m = json.dumps(dict(schema="x369.corpus.v1", assets=[a])).encode()
                (d / "manifest.json").write_bytes(m)
                return dict(manifest=name+"/manifest.json", sha256=digest(m))
            a = batch("a", "agda", "train", "same")
            b = batch("b", "lean", "heldout", "same")
            def spec():
                return json.dumps(dict(schema="x369.corpus-union.v1", batches=[a,b])).encode()
            with self.assertRaisesRegex(ValueError, "cross-split"):
                combine(root, spec())
            b = batch("b", "lean", "heldout", "different")
            m,r = combine(root, spec())
            self.assertEqual(len(r["assets"]), 2)
            self.assertEqual(r["manifest_sha256"], digest(m))
            b["sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "identity"):
                combine(root, spec())
