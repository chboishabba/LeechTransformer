import unittest,tempfile
from pathlib import Path
from scripts.x369_p0_learner import schedule,state
class P0(unittest.TestCase):
    def test_empty_and_orphan(self):
        s=dict(steps=5,chunk_steps=2)
        self.assertEqual(schedule(s),[2,4,5])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            self.assertEqual(state(p,s),(0,None))
            (p/"dense_step_000002.pt").touch()
            with self.assertRaisesRegex(ValueError,"orphan"):state(p,s)
