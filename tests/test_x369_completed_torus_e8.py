import unittest
import torch
from models.x369_completed_torus_e8 import (audit,transported_score,
    source_consumer_probe,native_translate,native_to_e8,e8_to_native,
    encode_completed,decode_completed,pointed_translate,full_sheet_translate)

class CompletedTorusE8(unittest.TestCase):
    def test_original_fourier_e8_consumer_squares(self):
        q=audit()
        self.assertEqual(q["counts"],dict(translation=9,composition=81,root_images=2160))
        self.assertLess(max(q["errors"].values()),1e-10)

    def test_actual_score_and_history_weld(self):
        from tests.test_x369_geometric_p0 import fixture
        m=fixture().double().eval()
        d=m.cfg.d_model;core=m.blocks[-1].moe
        g=torch.Generator().manual_seed(369)
        x=torch.randn(2,d,generator=g,dtype=torch.float64)
        h=torch.randn(2,core.num_experts,d,generator=g,dtype=torch.float64)
        theta=torch.randn(1,d,generator=g,dtype=torch.float64)
        torch.testing.assert_close(transported_score(x,theta),x@theta.T,atol=1e-12,rtol=1e-12)
        q=source_consumer_probe(core,x,h)
        self.assertTrue(q["ordered_ids_equal"])
        self.assertTrue(q["signs_equal"])
        self.assertLess(max(q["mixture_max_error"],q["output_max_error"],q["history_max_error"]),1e-10)

    def test_zero_modes_and_moving_centre(self):
        sheet=torch.arange(9,dtype=torch.float64)
        a,m=encode_completed(sheet);b,n=encode_completed(sheet+7)
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
        self.assertEqual(float(n-m),7.)
        torch.testing.assert_close(decode_completed(b,n),sheet+7,atol=1e-12,rtol=1e-12)
        off=sheet[1:]-sheet[:1]
        x,c=pointed_translate(off,sheet[:1],(1,0))
        self.assertNotEqual(float(c),float(sheet[0]))
        torch.testing.assert_close(torch.cat((c,x+c)),full_sheet_translate(sheet,(1,0)),atol=0,rtol=0)

    def test_full_432_completion_and_three_axes(self):
        from itertools import product
        from models.x369_completed_torus_e8 import (complete_native,reopen_native_completed,
            completed_action,native_action)
        g=torch.Generator().manual_seed(369)
        x=torch.randn(2,384,generator=g,dtype=torch.float64)
        m=torch.randn(2,16,3,1,generator=g,dtype=torch.float64)
        sheet=complete_native(x,m)
        self.assertEqual(sheet.shape,(2,16,3,9))
        a,b=reopen_native_completed(sheet)
        torch.testing.assert_close(a,x,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(b,m,atol=1e-12,rtol=1e-12)
        for s,t,u in product(range(3),repeat=3):
            full=completed_action(sheet,s,(t,u))
            expected=complete_native(native_action(x,s,(t,u)),m.roll(-s,dims=-2))
            torch.testing.assert_close(full,expected,atol=1e-11,rtol=1e-11)
