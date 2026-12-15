import json
from pathlib import Path
import tempfile
import unittest
from scripts.x369_formal_source_spans import bind, reopen_span
from scripts.x369_corpus_admission import digest

class FormalSpans(unittest.TestCase):
    def test_unicode_and_exact_residual(self):
        raw = "aαb".encode()
        self.assertEqual(b"".join(reopen_span(raw, 1, 3)), raw)
        with self.assertRaises(UnicodeDecodeError):
            reopen_span(raw, 1, 2)
    def test_binding_and_no_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = b"theorem source"
            (root/"a").write_bytes(raw)
            row = dict(id="a", family="lean", revision="rev", lineage="a", group="a",
                       split="train", path="a", sha256=digest(raw), parents=[], reviewed=True)
            m = json.dumps(dict(schema="x369.corpus.v1", assets=[row])).encode()
            s = dict(id="s", asset="a", start=0, end=7, span_sha256=digest(b"theorem"),
                     theorem_ref="t", goal_ref="g", evidence=[])
            def run():
                return bind(root,m,json.dumps(dict(schema="x369.formal-spans.v1",
                            manifest_sha256=digest(m), spans=[s])).encode())
            self.assertFalse(run()["spans"][0]["kernel_acceptance"])
            s["evidence"] = ["missing"]
            with self.assertRaisesRegex(ValueError, "evidence"): run()
            s["evidence"] = []
            s["end"] = 8
            with self.assertRaisesRegex(ValueError, "span byte mismatch"): run()
