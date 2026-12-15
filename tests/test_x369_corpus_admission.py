import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts.x369_corpus_admission import admit

class CorpusAdmission(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rows = []
    def add(self, name, family="agda", split="train", group=None, parents=(), raw=None):
        raw = raw if raw is not None else name.encode()
        (self.root / name).write_bytes(raw)
        a = dict(id=name, family=family, revision="rev-"+name, lineage=name,
                 split=split, path=name, sha256=hashlib.sha256(raw).hexdigest(),
                 parents=list(parents), group=group or name, reviewed=True)
        self.rows.append(a)
        return a
    def run_admission(self):
        return admit(json.dumps(dict(schema="x369.corpus.v1", assets=self.rows)).encode(), self.root)
    def test_multisource_and_no_payload(self):
        self.add("a")
        self.add("b", "lean", group="a", parents=["a"])
        self.add("c", "gpt", split="heldout")
        r = self.run_admission()
        self.assertEqual(len(r["assets"]), 3)
        self.assertFalse(r["kernel_acceptance"])
        self.assertNotIn("path", r["assets"][0])
        self.assertFalse(r["payloads_included"])
    def test_group_leak(self):
        self.add("a")
        self.add("b", "lean", "heldout", group="a")
        with self.assertRaisesRegex(ValueError, "cross-split"): self.run_admission()
    def test_exact_duplicate_leak(self):
        self.add("a", raw=b"same")
        self.add("b", split="heldout", raw=b"same")
        with self.assertRaisesRegex(ValueError, "cross-split"): self.run_admission()
    def test_parent_leak_and_missing(self):
        self.add("a")
        b = self.add("b", split="heldout", parents=["a"])
        with self.assertRaisesRegex(ValueError, "parent"): self.run_admission()
        b["parents"] = ["missing"]
        with self.assertRaisesRegex(ValueError, "parent"): self.run_admission()
    def test_cycle(self):
        self.add("a", parents=["b"])
        self.add("b", parents=["a"])
        with self.assertRaisesRegex(ValueError, "cyclic"): self.run_admission()
    def test_tamper(self):
        self.add("a")
        (self.root / "a").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "byte mismatch"): self.run_admission()
    def test_unreviewed(self):
        self.add("a", "gpt")["reviewed"] = False
        with self.assertRaisesRegex(ValueError, "metadata"): self.run_admission()
    def test_path_escape(self):
        self.add("a")["path"] = "../a"
        with self.assertRaisesRegex(ValueError, "unsafe"): self.run_admission()
