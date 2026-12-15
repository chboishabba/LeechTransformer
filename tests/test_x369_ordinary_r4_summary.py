import tempfile,unittest
from pathlib import Path
from scripts.x369_ordinary_r4_summary import summarize
class RouteSummary(unittest.TestCase):
    def test_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=summarize(Path(tmp),{"schedule":[10,20]},4)
            self.assertEqual(len(r["trajectories"]),9)
            self.assertEqual(r["paired_comparisons"],[])
            self.assertFalse(r["complete"])
