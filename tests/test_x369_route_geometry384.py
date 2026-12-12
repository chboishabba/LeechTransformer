import unittest
import torch
from scripts.x369_route_geometry384 import (lanes,reopen_lanes,chart,unchart,
    metric_chart,metric_reopen,fisher_direction,relative_design,metric_route_step)

class Geometry384(unittest.TestCase):
    def test_native_layout_and_dual(self):
        x=torch.arange(384,dtype=torch.float64)
        self.assertEqual(lanes(x).shape,(16,3,8))
        self.assertTrue(torch.equal(reopen_lanes(lanes(x)),x))
        g=torch.Generator().manual_seed(41)
        x=torch.randn(4,384,generator=g,dtype=torch.float64)
        y=torch.randn(4,384,generator=g,dtype=torch.float64)
        torch.testing.assert_close(unchart(chart(x)),x,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(unchart(chart(y,dual=True),dual=True),y,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close((chart(x)*chart(y,dual=True)).sum((-3,-2,-1)),
                                   (x*y).sum(-1),rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(metric_reopen(metric_chart(x)),x,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close((metric_chart(x)*metric_chart(y)).sum(-1),
                                   (x*y).sum(-1),rtol=1e-12,atol=1e-12)

    def test_actual_metric_chart_block_pair_incidence(self):
        # Every unit source coordinate touches all four frequency pairs,
        # but only its own original 24D block. No GPU chart equivalence
        # or arbitrary update bitwise nonzero claim.
        for dtype in (torch.float32,torch.float64):
            y=metric_chart(torch.eye(384,dtype=dtype)).reshape(384,16,3,4,2)
            block=torch.arange(384)//24
            support=y.abs().sum(dim=(2,4))>0
            expected=torch.nn.functional.one_hot(block,16).bool()[:,:,None].expand_as(support)
            self.assertTrue(torch.equal(support,expected))
            self.assertGreater(float(y[torch.arange(384),block,0].norm(dim=-1).min()),.20)

    def test_fisher_native_residual(self):
        g=torch.Generator().manual_seed(19)
        # Few observed relative score rows, many unobserved directions.
        D=torch.randn(9,384,generator=g,dtype=torch.float64)
        w=torch.rand(9,generator=g,dtype=torch.float64)*.25
        v=D.T@torch.randn(9,generator=g,dtype=torch.float64)
        z,q=fisher_direction(metric_chart(D),w,metric_chart(v),iters=512,tolerance=1e-9)
        self.assertTrue(q["converged"])
        x=metric_reopen(z)
        H=D.T@(w[:,None]*D)+q["ridge"]*torch.eye(384,dtype=D.dtype)
        torch.testing.assert_close(H@x,v,rtol=1e-7,atol=1e-7)
        self.assertGreater(float(v@x),0.)
        self.assertEqual(q["rank_upper_bound"],9)

    def test_zero_design(self):
        D=torch.zeros(2,384);w=torch.ones(2)*.25;g=torch.zeros(384)
        x,q=fisher_direction(D,w,g)
        self.assertTrue(q["converged"]);self.assertEqual(float(x.norm()),0.)

    def test_actual_model_route(self):
        from tests.test_x369_geometric_p0 import fixture
        from scripts.x369_geometric_learning import task
        m=fixture()
        pr=task(torch.tensor([[1,2,3,4]]),"block",2,41,2)
        q=metric_route_step(m,pr,3e-5,.001)
        self.assertEqual(q["backward_calls"],0)
        self.assertLessEqual(q["objective_after"],q["objective_before"])
        if q["route_accepted"]:
            self.assertTrue(q["full_source_replay"])
            self.assertTrue(q["metric_solve"]["converged"])


    def test_fp32_restarted_solver_keeps_original_gate(self):
        gen=torch.Generator().manual_seed(369)
        D=torch.randn(48,384,generator=gen)*torch.linspace(.25,2.,384)
        w=torch.rand(48,generator=gen)*.25
        g=D.T@torch.randn(48,generator=gen)
        x,q=fisher_direction(D,w,g)
        actual=float((D.T@(w*(D@x))+q["ridge"]*x-g).norm()/g.norm())
        self.assertEqual(q["iteration_budget"],128)
        self.assertAlmostEqual(q["residual_relative"],actual,places=6)
        if q["converged"]:self.assertLessEqual(actual,1.01e-5)


    def test_direct_observed_rows_preserve_nullspace(self):
        from scripts.x369_route_geometry384 import observed_row_direction
        gen=torch.Generator().manual_seed(77)
        D=torch.randn(12,384,generator=gen,dtype=torch.float64)
        D[1]=D[0];D[3].zero_()
        w=torch.rand(12,generator=gen,dtype=D.dtype);w[4]=0.
        g=torch.randn(384,generator=gen,dtype=D.dtype)
        x,q=observed_row_direction(D,w,g,.02,1e-9)
        self.assertTrue(q["converged"])
        H=D.T@(w[:,None]*D)+.02*torch.eye(384,dtype=D.dtype)
        torch.testing.assert_close(H@x,g,atol=1e-8,rtol=1e-8)
        torch.testing.assert_close(x,torch.linalg.solve(H,g),atol=1e-8,rtol=1e-8)
    def test_native_factor_and_general_rhs(self):
        from scripts.x369_route_geometry384 import native_spd_solve
        from unittest.mock import patch
        A=torch.tensor([[4.,1.,2.],[1.,3.,0.],[2.,0.,5.]],dtype=torch.float64)
        b=torch.tensor([2.,-1.,3.],dtype=A.dtype)
        with patch("torch.linalg.cholesky_ex",side_effect=RuntimeError("fixture unavailable")):
            x,backend=native_spd_solve(A,b)
        self.assertEqual(backend,"native_ldl")
        torch.testing.assert_close(A@x,b,rtol=1e-12,atol=1e-12)


    def test_actual_route_owned_spectral_observation(self):
        import os,struct
        from fractions import Fraction
        from tests.test_x369_geometric_p0 import fixture
        from scripts.x369_geometric_learning import task
        from models.x369_persistent_spectral_session import LearnedRouteResidualSession
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR owned session binary required")
        m=fixture();pr=task(torch.tensor([[1,2,3,4]]),"block",2,41,2)
        class Recording(LearnedRouteResidualSession):
            def observe(self,d,w):
                self.rows=(metric_chart(d[self.row_index:self.row_index+1]).flatten().detach().clone(),
                           metric_chart(w[None,:]).flatten().detach().clone())
                return super().observe(d,w)
        gen=("01"*32,"02"*32,1,1)
        previous=None
        with Recording(generation=gen,executable=exe,tolerance=1e-6) as obs:
            for _ in range(2):
                q=metric_route_step(m,pr,3e-5,.001,spectral_observer=obs)
                self.assertLessEqual(q["objective_after"],q["objective_before"])
                if q["route_accepted"]:self.assertTrue(q["full_source_replay"])
                receipt=q["native_spectral_observation"];got=receipt["decision"]
                self.assertFalse(receipt["route_authority"]);self.assertIsNotNone(got)
                a,b=obs.rows
                exact=sum((Fraction(float(x))*Fraction(float(y)) for x,y in zip(a,b)),Fraction(0))
                self.assertLessEqual(abs(Fraction(got["score"])-exact),Fraction(got["error_upper"]))
                bits=tuple(tuple(struct.pack(">d",float(x)) for x in row) for row in (a,b))
                if previous is not None:
                    mask=0
                    for i in range(len(bits[0])):
                        if any(bits[j][i]!=previous[j][i] for j in range(2)):mask|=1<<((i%8)//2)
                    self.assertEqual(receipt["dirty_mask"],mask)
                previous=bits

    def test_observer_failure_restores_route_parameter(self):
        from tests.test_x369_geometric_p0 import fixture
        from scripts.x369_geometric_learning import task
        m=fixture();pr=task(torch.tensor([[1,2,3,4]]),"block",2,41,2)
        p=m.blocks[-1].moe.c3_residual_weight;old=p.detach().clone()
        class Refusing:
            closed=False
            def observe(self,*_):raise RuntimeError("fixture native observation failure")
            def close(self):self.closed=True
        obs=Refusing()
        with self.assertRaisesRegex(RuntimeError,"fixture native observation failure"):
            metric_route_step(m,pr,3e-5,.001,spectral_observer=obs)
        self.assertTrue(obs.closed);self.assertTrue(torch.equal(p,old))
