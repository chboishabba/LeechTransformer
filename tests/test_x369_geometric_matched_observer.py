import unittest
from scripts.x369_geometric_matched_observer import merge

class MatchedObserver(unittest.TestCase):
    def test_paired_token_weighting(self):
        ident={"shard_rows":1}
        def row(i,n,base,other):
            return dict(row=i,target_tokens=n,full_loss_sum=base,full_top1_correct=0,
                interventions={k:dict(loss_sum=other,top1_correct=0,logit_max_error=0.)
                    for k in ("dc_only","zero_residual")})
        a=dict(identity=ident,start=0,end=1,rows=[row(0,2,4.,5.)])
        b=dict(identity=ident,start=1,end=2,rows=[row(1,8,8.,7.5)])
        q=merge([a,b],ident,2)
        self.assertAlmostEqual(q["full_ce_nats"],1.2)
        self.assertAlmostEqual(q["interventions"]["dc_only"]["ce_minus_full"],.05)
        self.assertEqual(q["interventions"]["dc_only"]["rows_better"],1)
        with self.assertRaises(ValueError):merge([a],ident,2)
        with self.assertRaises(ValueError):merge([b,a],ident,2)
