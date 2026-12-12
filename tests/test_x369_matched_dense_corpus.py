import unittest
import torch
from models.model import LeechGPT,LeechConfig
from scripts.x369_matched_dense_corpus import initial
class MatchedDense(unittest.TestCase):
    def test_common_initial_function(self):
        donor=LeechGPT(LeechConfig(vocab_size=32,d_model=24,n_heads=1,n_layers=1,block_size=8))
        for family in ("fresh","warm"):
            a=initial(donor,family+"_off",41,.01).eval()
            b=initial(donor,family+"_on",41,.01).eval()
            self.assertTrue(all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items()))
            x=torch.tensor([[1,2,3]])
            with torch.no_grad():self.assertTrue(torch.equal(a(x)[0],b(x)[0]))
            self.assertEqual(a.cfg.lambda_geo,0)
            self.assertEqual(b.cfg.lambda_geo,.01)
