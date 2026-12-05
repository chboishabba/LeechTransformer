import unittest
from scripts.x369_historical_pilot_phase import verify_checkpoint
class PilotPhase(unittest.TestCase):
    def test_bound(self):
        i=dict(kind="x369_historical_seed_training.v1",schedule=[0,10])
        q=dict(kind=i["kind"],identity=i,step=10,probe="p")
        r=dict(identity=i,step=10,probe="p")
        self.assertEqual(verify_checkpoint(q,r,i),10)
        r["probe"]="other"
        with self.assertRaisesRegex(ValueError,"identity"):verify_checkpoint(q,r,i)
