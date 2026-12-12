import json
import unittest
from scripts.x369_research_trajectory import project

class ResearchTrajectory(unittest.TestCase):
    def setUp(self):
        self.inventory = {"manifest_sha256": "m", "assets": [
            {"id": "a", "split": "train", "parents": [], "sha256": "a"},
            {"id": "b", "split": "train", "parents": ["a"], "sha256": "b"},
            {"id": "c", "split": "heldout", "parents": [], "sha256": "c"}]}
        self.edge = dict(id="e", before="a", after="b", goal="g", action="a1",
                         consumer="C", residual="r", kind="think",
                         outcome="closed_for_consumer", evidence=["b"])
    def run_projection(self):
        return project(self.inventory, json.dumps(dict(schema="x369.research-links.v1",
                      manifest_sha256="m", edges=[self.edge])).encode())
    def test_claim_never_promoted(self):
        r = self.run_projection()
        self.assertIsNone(r["edges"][0]["verified_outcome"])
        self.assertFalse(r["kernel_acceptance"])
    def test_missing_evidence(self):
        self.edge["evidence"] = []
        with self.assertRaisesRegex(ValueError, "without evidence"): self.run_projection()
    def test_cross_split(self):
        self.edge["evidence"] = ["c"]
        with self.assertRaisesRegex(ValueError, "cross-split"): self.run_projection()
    def test_reverse_not_history(self):
        self.edge["before"], self.edge["after"] = "b", "a"
        with self.assertRaisesRegex(ValueError, "direct historical"): self.run_projection()
