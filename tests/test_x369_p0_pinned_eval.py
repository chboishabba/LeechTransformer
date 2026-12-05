import unittest
from scripts.x369_p0_pinned_eval import merge
class ShardedDevelopment(unittest.TestCase):
    def test_weighted_and_complete(self):
        i={"shard_rows":2}
        a=dict(identity=i,start=0,end=2,loss_sum=6.,target_tokens=6,top1_correct=3)
        b=dict(identity=i,start=2,end=3,loss_sum=6.,target_tokens=3,top1_correct=1)
        q=merge([a,b],i,3,4)
        self.assertAlmostEqual(q["ce_nats"],12/9)
        self.assertEqual(q["top1_correct"],4)
        self.assertTrue(q["full_development_coverage"])
        for bad in ([a],[b,a],[a,a,b],[a,{**b,"target_tokens":2}]):
            with self.assertRaises(ValueError):merge(bad,i,3,4)
