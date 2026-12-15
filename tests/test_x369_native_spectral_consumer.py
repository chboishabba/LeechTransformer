"""Native end-to-end receiver, requires explicit built SLR binary; no fallback."""
import os
from pathlib import Path
from fractions import Fraction
import unittest
import torch
from models.x369_completed_torus_e8 import certified_transported_score, transported_score
from scripts.x369_route_geometry384 import metric_chart

class NativeSpectralConsumer(unittest.TestCase):
    def test_actual_source_chart(self):
        exe = os.environ.get("SL_SPECTRAL_CUT_BIN")
        if not exe or not Path(exe).is_file():
            self.skipTest("native SLR binary not supplied")
        g=torch.Generator().manual_seed(369)
        x=torch.randn(2,384,generator=g,dtype=torch.float64)
        w=torch.randn(3,384,generator=g,dtype=torch.float64)
        a=metric_chart(x);b=metric_chart(w)
        receipt=certified_transported_score(x,w,tolerance=1e-8,native_executable=exe)
        self.assertEqual(receipt["shape"],(2,3))
        self.assertTrue(receipt["full_input_observed"])
        source=transported_score(x,w)
        for k,row in enumerate(receipt["receipts"]):
            self.assertIsNotNone(row)
            i,j=divmod(k,3)
            exact=sum((Fraction(float(v))*Fraction(float(u)) for v,u in zip(a[i],b[j])),Fraction(0))
            self.assertLessEqual(abs(Fraction(row["score"])-exact),Fraction(row["total_error_upper"]))
            self.assertLessEqual(abs(float(source[i,j])-row["score"]),1e-8)
        loose=certified_transported_score(x,w,tolerance=1e6,native_executable=exe)
        self.assertTrue(all(row["pairs_per_block"]==0 for row in loose["receipts"]))
        strict=certified_transported_score(x,w,tolerance=0.,native_executable=exe)
        self.assertTrue(all(row is None for row in strict["receipts"]))

    def test_missing_binary_refuses(self):
        with self.assertRaises(FileNotFoundError):
            certified_transported_score(torch.zeros(1,24),torch.zeros(1,24),
                 tolerance=1.,native_executable="/nonexistent/sl-spectral-cut")

if __name__=="__main__":
    unittest.main()
