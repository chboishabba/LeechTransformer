import unittest
from scripts.x369_geometric_campaign import trace_summary

class CampaignReporting(unittest.TestCase):
    def test_weighted_rate_and_distinct_losses(self):
        q=trace_summary([dict(step=1,row_indices=[0],target_tokens=8,seconds=2.,tokens_per_second=4.,peak_bytes=32,train_ce_before=4.,train_ce_after=3.),
            dict(step=2,row_indices=[1],target_tokens=12,seconds=3.,tokens_per_second=4.,peak_bytes=64,train_ce_before=5.)])
        self.assertEqual(q["target_tokens"],20)
        self.assertEqual(q["seconds"],5.)
        self.assertEqual(q["tokens_per_second"],4.)
        self.assertEqual(q["peak_allocated_bytes"],64)
        self.assertIsNone(q["train_ce_after"])
        self.assertEqual(q["points"][1]["tokens"],20)
        self.assertEqual(q["points"][0]["ce_after"],3.)
    def test_empty(self):
        q=trace_summary([])
        self.assertEqual(q["steps"],0)
        self.assertIsNone(q["tokens_per_second"])
