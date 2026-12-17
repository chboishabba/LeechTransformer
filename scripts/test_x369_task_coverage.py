import unittest
from scripts.x369_resident_task_campaign import coverage


class Coverage(unittest.TestCase):
    def test_reported_schedule(self):
        c = coverage(41795, 64, 512, 12, 128, 25)
        self.assertEqual(c["candidate_visits"], 49545216)
        self.assertEqual(c["selection_positions"], 387072)
        self.assertEqual(c["evaluation_positions"], 2633085)
        self.assertFalse(c["cumulative_training_qualified"])

    def test_exact_schedule_with_partial_final_batch(self):
        for total in range(1, 16):
            for batch in range(1, 10):
                for rounds in range(1, 25):
                    steps = [list(range(i, min(total, i+batch))) for i in range(0, total, batch)]
                    rows = [j for i in range(rounds) for j in steps[i % len(steps)]]
                    c = coverage(total, 4, batch, rounds, 17, 2.0)
                    self.assertEqual(c["candidate_visits"], len(rows)*3*17)
                    self.assertEqual(c["selection_positions"], len(set(rows))*3)
                    self.assertEqual(c["replay_positions"], (len(rows)-len(set(rows)))*3)
                    self.assertIsNone(c["distinct_source_transitions"])
