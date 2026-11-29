import unittest
from scripts.x369_historical_pilot_trajectory import join
def pair(t):
    i=dict(kind="x369_historical_seed_training.v1",scope="seed",arm="warm",seed=41,task_sha256="task")
    r=dict(identity=i,step=t,sha256=str(t),release_admitted=False,train={},composition={},
           train_seconds=t,peak_allocated_bytes=1)
    a=dict(schema="x369.historical-pilot-phase.v1",pilot_receipt_sha256="r",
           pilot_checkpoint_sha256=str(t),pilot_manifest_sha256="m",step=t,
           contexts=2,pairs=16,horizon=1,training_steps=0,release_admitted=False,
           phase=dict(rank=0,admitted=False),**{k:i[k] for k in ("scope","arm","seed","task_sha256")})
    return a,r,"r"
class Trajectory(unittest.TestCase):
    def test_missing_not_interpolated(self):
        v=join([pair(0),pair(20)],[0,10,20])
        self.assertEqual(v["missing_steps"],[10])
        self.assertFalse(v["records"][1]["cross_time"]["admitted"])
        self.assertFalse(v["phase_sequence_certified"])
    def test_mixed(self):
        p=pair(10);p[0]["seed"]=42
        with self.assertRaisesRegex(ValueError,"binding"):join([pair(0),p],[0,10])
