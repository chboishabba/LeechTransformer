import json
from pathlib import Path
import tempfile
import unittest
from scripts.x369_chat_corpus_acquire import acquire, canonical
from scripts.x369_corpus_admission import digest

class ChatCorpus(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mapping = {"root": {"id": "root", "parent": None, "message": None}}
        self.selected = []
        self.add("u", "root", "user")
        self.add("a", "u", "assistant")
        self.add("b", "u", "assistant")
    def add(self, node, parent, role):
        content = {"content_type": "text", "parts": [node]}
        self.mapping[node] = dict(id=node, parent=parent,
                                  message=dict(id=node, author={"role": role}, content=content))
        self.selected.append(dict(node=node, id=node, reviewed=True,
                             sha256=digest(canonical({"role": role, "parts": [node]}))))
    def run_gate(self, exclusions=None):
        raw = canonical([{"id": "c", "mapping": self.mapping}])
        conversation = dict(conversation_id="c", lineage="c", group="g",
                            split="train", messages=self.selected)
        if exclusions is not None: conversation["excluded_ancestors"] = exclusions
        spec = canonical(dict(schema="x369.chat-selection.v1", export_sha256=digest(raw),
                              conversations=[conversation]))
        return acquire(raw, spec, self.root / "out")
    def test_branches(self):
        r = self.run_gate()
        rows = {x["id"]: x for x in r["assets"]}
        self.assertEqual(rows["a"]["parents"], ["u"])
        self.assertEqual(rows["b"]["parents"], ["u"])
        self.assertFalse(r["kernel_acceptance"])
    def test_missing_parent(self):
        self.selected.pop(0)
        with self.assertRaisesRegex(ValueError, "unselected"): self.run_gate()
    def test_changed_bytes(self):
        self.mapping["a"]["message"]["content"]["parts"] = ["changed"]
        with self.assertRaisesRegex(ValueError, "byte mismatch"): self.run_gate()
    def test_unsupported(self):
        self.mapping["a"]["message"]["content"]["content_type"] = "image"
        with self.assertRaisesRegex(ValueError, "unsupported"): self.run_gate()

    def test_reviewed_system_ancestor(self):
        self.mapping["root"]["message"] = {"author": {"role": "system"}, "content": {}}
        with self.assertRaisesRegex(ValueError, "unselected"): self.run_gate()
        r = self.run_gate({"root": digest(canonical(self.mapping["root"]))})
        self.assertEqual(len(r["assets"]), 3)
