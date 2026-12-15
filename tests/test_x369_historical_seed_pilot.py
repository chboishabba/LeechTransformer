import unittest
from types import SimpleNamespace
from scripts.run_x369_historical_seed_pilot import plan
class PilotRegistration(unittest.TestCase):
    def test_fixed_scope(self):
        a=SimpleNamespace(steps=2000,chunk_steps=100,source_head="h",sha256="d",
            phase_manifest_sha256="m",phase_receipt_sha256="r",batch_size=128,
            contexts=2,null_seed=719)
        p=plan(a)
        self.assertEqual(len(p["arms"])*len(p["seeds"]),15)
        self.assertEqual(p["schedule"],list(range(0,2001,100)))
        self.assertFalse(p["heldout_selection"])
        self.assertEqual(p["optimizer_policy"],"reset_all_arms")

    def test_affine_scope_is_separate(self):
        a=SimpleNamespace(steps=20,chunk_steps=10,source_head="h",sha256="d",
            phase_manifest_sha256="m",phase_receipt_sha256="r",batch_size=128,
            contexts=2,null_seed=719,scope="readout")
        p=plan(a)
        self.assertEqual(p["scope"],"readout")
        self.assertIn("relative_phase",p["arms"])
        self.assertNotIn("equivariant_plus_null",p["arms"])
