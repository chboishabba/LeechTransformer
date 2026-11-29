"""Receipt and sustained-driver boundary tests; no GPU acceptance implied."""
import tempfile,unittest
from pathlib import Path
from scripts.x369_p0_recover import receipt_source
from scripts.x369_p0_learner import active_state,run_lock

class Recovery(unittest.TestCase):
    def test_receipt_binding(self):
        q=dict(kind="native_c2_bounded_early_even_warmstart",output_sha256="a"*64,
               release_admitted=False)
        self.assertEqual(receipt_source(q,"a"*64),"repaired_c2")
        with self.assertRaises(ValueError):receipt_source(q,"b"*64)
        self.assertEqual(receipt_source(dict(student_candidate_sha256="a"*64,
            candidate_only=True),"a"*64),"historical_student_candidate")
        with self.assertRaises(ValueError):receipt_source(dict(kind="x369_ordered_final_state"),"a"*64)
    def test_empty_and_locked(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"run"
            self.assertEqual(active_state(d,{}),(0,None,None))
            with run_lock(d):
                self.assertFalse(d.exists())
                with self.assertRaisesRegex(ValueError,"run lock"):
                    with run_lock(d):pass
            with run_lock(d):pass
            d.mkdir();(d/"unexpected").touch()
            with self.assertRaisesRegex(ValueError,"unregistered"):
                active_state(d,{})
