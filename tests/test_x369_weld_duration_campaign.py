import unittest
from scripts.x369_weld_duration_campaign import TARGETS,MIN_RATE
class DurationCampaign(unittest.TestCase):
    def test_targets(self):
        self.assertEqual(TARGETS,(900,1800,3600));self.assertEqual(MIN_RATE,900.)
if __name__=="__main__":unittest.main()
