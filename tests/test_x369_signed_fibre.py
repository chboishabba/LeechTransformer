"""Source tests for binary forgetful observation, NOT a GPU acceptance receipt."""
import unittest
from itertools import product
import torch
from models.x369_signed_fibre import (SignedFibre,encode,reopen,atlas,support_fibre,
    support_readout,corner_from_storage,corner_storage,antipode,cycle,consumer_descends)
from models.x369_binary_hyperfabric import (native_corner_field,reopen_native_corner_field,
    score_features,hyper_reopen,split_pair_score,join_pair_score,conjugate_pair_score,
    conjugate_spatial_chart,pair_orientation_receipt)
from scripts.x369_hyperfabric_learning import signed_pair_fisher

class SignedFibreTests(unittest.TestCase):
    def test_recursive_atlas(self):
        for depth in range(7):
            fibres=atlas(depth)
            self.assertEqual(len(fibres),3**depth)
            self.assertEqual(len(set(fibres)),3**depth)
            self.assertEqual(len({support_readout(f) for f in fibres}),2**depth)
            for f in fibres:
                self.assertEqual(encode(reopen(f)),f)
                self.assertEqual(len(support_fibre(f.support)),2**sum(f.support))
                for i in range(depth):
                    axes=(i,)
                    self.assertEqual(antipode(antipode(f,axes),axes),f)
                    self.assertEqual(cycle(cycle(cycle(f,axes),axes),axes),f)
                    self.assertEqual(antipode(cycle(antipode(f,axes),axes),axes),
                        cycle(cycle(f,axes),axes))
            corners=[corner_from_storage(i,depth) for i in range(2**depth)]
            self.assertEqual({f.support for f in corners},{(True,)*depth})
            self.assertEqual([corner_storage(f) for f in corners],list(range(2**depth)))
        with self.assertRaises(ValueError):SignedFibre((False,),(True,))
        with self.assertRaises(ValueError):corner_storage(encode((0,1)))

    def test_current_and_future_consumer(self):
        f=atlas(1);a,b=encode((-1,)),encode((1,))
        self.assertEqual(a.support,b.support)
        self.assertNotEqual(cycle(a,(0,)).support,cycle(b,(0,)).support)
        self.assertTrue(consumer_descends(f,lambda t:abs(t[0]))[0])
        self.assertFalse(consumer_descends(f,lambda t:t[0])[0])
        self.assertFalse(consumer_descends(f,lambda t:abs(reopen(cycle(encode(t),(0,)))[0]))[0])

    def test_no_invented_midpoint(self):
        x=torch.arange(384,dtype=torch.float64)
        f=native_corner_field(x)
        self.assertEqual(len(f),16)
        self.assertEqual(len({k.support for k in f}),1)
        self.assertNotIn(encode((0,0,0,0)),f)
        self.assertTrue(torch.equal(reopen_native_corner_field(f),x))
        f.pop(next(iter(f)))
        with self.assertRaises(ValueError):reopen_native_corner_field(f)

    def test_actual_oriented_score(self):
        g=torch.Generator().manual_seed(369)
        x=torch.randn(2,384,generator=g,dtype=torch.float64)
        h=torch.randn(2,384,generator=g,dtype=torch.float64)
        y=score_features(x,h,"pair")
        self.assertTrue(torch.equal(join_pair_score(*split_pair_score(y)),y))
        reflected=score_features(conjugate_spatial_chart(x),conjugate_spatial_chart(h),"pair")
        torch.testing.assert_close(reflected,conjugate_pair_score(y),atol=1e-10,rtol=1e-10)
        # Explicit source wave pair: (1,0) and (0,+/-1).
        a=torch.zeros(1,384,dtype=torch.float64);a[0,0]=1
        b=torch.zeros_like(a);b[0,1]=1
        left=score_features(hyper_reopen(a),hyper_reopen(b),"pair")
        right=score_features(hyper_reopen(a),hyper_reopen(-b),"pair")
        torch.testing.assert_close(left.abs(),right.abs(),atol=1e-11,rtol=1e-11)
        self.assertGreater(float((left-right).norm()),1.)
        theta=torch.zeros_like(a);theta[0,1]=1
        receipt=pair_orientation_receipt(left,theta,torch.ones(1,dtype=a.dtype))
        self.assertGreater(receipt["reflection_relative_score_change_max"],1.)
        self.assertFalse(receipt["orientation_discarded"])

    def test_dual_signed_fisher(self):
        rng=torch.Generator().manual_seed(19)
        D=torch.randn(7,24,generator=rng,dtype=torch.float64)
        w=torch.rand(7,generator=rng,dtype=D.dtype)*.25
        c=torch.randn(7,generator=rng,dtype=D.dtype)
        g=D.T@(w*c)
        x,q=signed_pair_fisher(D,w,c,g,iters=128,tolerance=1e-9)
        self.assertTrue(q["converged"]);self.assertEqual(q["solver"],"signed_row_dual")
        H=D.T@(w[:,None]*D)+q["ridge"]*torch.eye(24,dtype=D.dtype)
        torch.testing.assert_close(H@x,g,atol=1e-8,rtol=1e-8)
        # An arbitrary gradient outside the row-space must not be projected away.
        g=torch.randn(24,generator=rng,dtype=D.dtype)
        x,q=signed_pair_fisher(D,w,c,g,iters=256,tolerance=1e-9)
        self.assertEqual(q["solver"],"full_signed_primal")
        self.assertTrue(q["converged"])
        torch.testing.assert_close(H@x,g,atol=1e-8,rtol=1e-8)

    def test_temporal_reverse(self):
        from models.x369_signed_fibre import two_reads,reopen_two_reads
        for depth in range(7):
            for f in atlas(depth):
                self.assertEqual(reopen_two_reads(*two_reads(f)),f)
        with self.assertRaises(ValueError):reopen_two_reads((False,),(False,))
