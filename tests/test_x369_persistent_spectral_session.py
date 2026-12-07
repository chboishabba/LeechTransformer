"""Actual frozen chart + native persistent session; explicit native binary."""
import os, unittest
from fractions import Fraction
import torch
from models.x369_completed_torus_e8 import persistent_transported_score_source
from scripts.x369_route_geometry384 import metric_chart

class PersistentSessionTest(unittest.TestCase):
    def test_original_chart_session(self):
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR session binary required")
        gen=("01"*32,"02"*32,1,2)
        g=torch.Generator().manual_seed(369)
        x=torch.randn(384,generator=g,dtype=torch.float64)
        w=torch.randn(384,generator=g,dtype=torch.float64)
        source=persistent_transported_score_source(x,w)
        a=metric_chart(x[None,:]).flatten();b=metric_chart(w[None,:]).flatten()
        exact=sum((Fraction(float(v))*Fraction(float(u)) for v,u in zip(a,b)),Fraction(0))
        with source.issue(generation=gen,executable=exe) as s:
            loose=s.query(current_generation=gen,tolerance=1e9,
                           provider=lambda _:self.fail("zero cut read"))
            self.assertEqual(loose["opened"],())
            got=s.query(current_generation=gen,tolerance=1e-8,provider=source.open)
            self.assertLessEqual(abs(Fraction(got["score"])-exact),Fraction(got["error_upper"]))
            self.assertIsNone(s.query(current_generation=gen,tolerance=0.,provider=source.open))
            with self.assertRaises(EOFError):
                s.query(current_generation=(*gen[:2],2,2),tolerance=1e9,
                        provider=lambda _:self.fail("stale generation read"))

if __name__=="__main__":unittest.main()
