import unittest
from scripts.x369_gate_f_disk_plan import plan
from scripts.x369_geometric_campaign import family_learning_summary

class GateF(unittest.TestCase):
    def test_disk_budget_includes_publication_and_reserve(self):
        q=plan([100,40],10,3,1000,reserve=100,margin=1.25)
        self.assertEqual(q["checkpoints_per_arm"],4)
        self.assertEqual(q["planned_checkpoint_bytes"],825)
        self.assertTrue(q["estimated_fits"])
        self.assertFalse(plan([100,40],10,3,924,reserve=100)["estimated_fits"])
        self.assertFalse(q["deleted"])
    def test_signed_family_yield_and_missing_metrics(self):
        q=family_learning_summary([
            dict(parameter="route",seconds=2.,target_tokens=10,train_ce_before=3.,train_ce_after=2.,metric_solve=dict(converged=True)),
            dict(parameter="route",seconds=3.,target_tokens=20,train_ce_before=2.,train_ce_after=2.5,metric_solve=dict(converged=False)),
            dict(parameter="other",seconds=1.,target_tokens=10)])
        r=q["groups"]["route"]
        self.assertEqual(r["mean_within_batch_ce_gain"],0.)
        self.assertEqual(r["metric_converged_visits"],1)
        self.assertEqual(r["positive_ce_visits"],1)
        self.assertIsNone(q["groups"]["other"]["mean_within_batch_ce_gain"])

if __name__=="__main__":unittest.main()
