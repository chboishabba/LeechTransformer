import unittest
import torch
from scripts.x369_dense_corpus_eval import geometry

class DenseGeometry(unittest.TestCase):
    def test_dc_and_zero_phase(self):
        r=geometry(torch.ones(2,3,6))
        self.assertIsNone(r["effective_rank"])
        self.assertTrue(all(all(x) for x in r["coordinate_triad"]["zero_amplitude"]))
        self.assertFalse(r["coordinate_triad"]["task_character_identified"])
    def test_rank_one(self):
        x=torch.tensor([[1.,0.,0.],[2.,0.,0.]])
        self.assertAlmostEqual(geometry(x)["effective_rank"],1.)
