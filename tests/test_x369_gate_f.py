import unittest
from scripts.x369_gate_f_disk_plan import plan,chain_work,cadence_options
from scripts.x369_geometric_campaign import family_learning_summary

class GateF(unittest.TestCase):
    def test_disk_budget_includes_publication_and_reserve(self):
        q=plan([100,40],10,3,1000,reserve=100,margin=1.25)
        self.assertEqual(q["checkpoints_per_arm"],4)
        self.assertEqual(q["planned_checkpoint_bytes"],825)
        self.assertTrue(q["estimated_fits"])
        self.assertFalse(plan([100,40],10,3,924,reserve=100)["estimated_fits"])
        self.assertFalse(q["deleted"])
    def test_full_prior_chain_work(self):
        q=chain_work([100,40],4)
        self.assertEqual(q["training_child_prior_checkpoint_hashes_per_arm"],6)
        self.assertEqual(q["training_child_nominal_hash_bytes"],[600,240])
        self.assertEqual(q["last_training_child_nominal_prior_hash_bytes"],[300,120])
        self.assertEqual(q["full_chain_nominal_hash_bytes"],[400,160])
        self.assertFalse(q["timeout_fit_certified"])
        self.assertEqual(chain_work([100],1)["training_child_nominal_hash_bytes"],[0])
        q=plan([100],1000,2,100000)
        self.assertEqual(q["observed_size_chain_work"]["training_child_prior_checkpoint_hashes_per_arm"],124750)
        self.assertEqual(q["planning_size_chain_work"]["training_child_nominal_hash_bytes"],[15593750])

    def test_cadence_alternatives_and_missing_clock(self):
        o=dict(max_step_seconds=2.,audit_seconds_per_checkpoint=.5,max_publish_seconds=3.)
        q=cadence_options([100],100,[2,10,50],2500,[o],reserve=0,margin=1.)
        self.assertEqual([v["checkpoints_per_arm"] for v in q["options"]],[50,10,2])
        self.assertEqual([v["estimated_disk_fits"] for v in q["options"]],[False,True,True])
        self.assertEqual([v["nominal_last_child_seconds"][0] for v in q["options"]],[31.5,27.5,103.5])
        self.assertEqual([v["partial_clock_estimate_fits"] for v in q["options"]],[True,True,False])
        self.assertTrue(all(not v["timeout_fit_certified"] for v in q["options"]))
        bad=cadence_options([100],100,[10],2500,[{}],reserve=0)
        self.assertIsNone(bad["options"][0]["partial_clock_estimate_fits"])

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
