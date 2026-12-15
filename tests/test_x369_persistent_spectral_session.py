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

    def test_native_sector_update(self):
        from models.x369_persistent_spectral_session import NativeSpectralSession
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR session binary required")
        gen=("01"*32,"02"*32,1,2); nxt=(*gen[:2],2,2)
        x=torch.tensor([1.,2.,0.,0.,3.,4.,0.,0.],dtype=torch.float64)
        w=torch.ones_like(x)
        y=x.clone();y[4:6]=torch.tensor([6.,7.],dtype=x.dtype)
        provider=lambda p:(y[2*p:2*p+2],w[2*p:2*p+2])
        with NativeSpectralSession(x,w,generation=gen,executable=exe) as sess:
            calls=[]
            def replace(p):
                calls.append(p)
                return provider(p)
            self.assertEqual(sess.advance(previous_generation=gen,next_generation=nxt,
                changed_mask=4,provider=replace),(2,))
            self.assertEqual(calls,[2])
            got=sess.query(current_generation=nxt,tolerance=1e-8,provider=provider)
            self.assertLessEqual(abs(got["score"]-16.),got["error_upper"])
            with self.assertRaises(EOFError):
                sess.query(current_generation=gen,tolerance=1e9,
                    provider=lambda _:self.fail("stale read"))

    def test_owned_exact_mask(self):
        from models.x369_persistent_spectral_session import NativeSpectralSession
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR owned session binary required")
        gen=("01"*32,"02"*32,1,2);nxt=(*gen[:2],2,3)
        x=torch.tensor([1.,2.,0.,0.,3.,4.,0.,0.],dtype=torch.float64)
        w=torch.ones_like(x)
        y=x.clone();y[4:6]=torch.tensor([6.,7.],dtype=x.dtype);y[6]=-0.
        v=w.clone();v[2]=2.
        with NativeSpectralSession(x,w,generation=gen,executable=exe,owned=True) as s:
            self.assertEqual(s.advance_owned(y,v,previous_generation=gen,next_generation=nxt),14)
            got=s.query_owned(current_generation=nxt,tolerance=1e-8)
            self.assertLessEqual(abs(got["score"]-16.),got["error_upper"])
            self.assertEqual(s.advance_owned(y,v,previous_generation=nxt,
                next_generation=(*gen[:2],3,3)),0)
            self.assertEqual(s.query_owned(current_generation=(*gen[:2],3,3),
                tolerance=1e9)["opened"],())
            with self.assertRaises(EOFError):
                s.query_owned(current_generation=nxt,tolerance=1e9)

    def test_exact_owned_transport_then_sparse_write(self):
        from models.x369_persistent_spectral_session import NativeSpectralSession
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR owned session binary required")
        g=("01"*32,"02"*32,1,2);n=(*g[:2],2,3);n2=(*g[:2],3,3)
        x=torch.tensor([1.,2.,0.,0.,3.,4.,0.,0.],dtype=torch.float64)
        w=torch.ones_like(x)
        with NativeSpectralSession(x,w,generation=g,executable=exe,owned=True) as s:
            s.transport_owned([13,4,2,3,9,0,6,7],previous_generation=g,next_generation=n)
            d=s.query_owned(current_generation=n,tolerance=1e-8)
            self.assertLessEqual(abs(d["score"]-10.),d["error_upper"])
            self.assertEqual(set(d["opened"]),{0,2})
            mask=s.replace_owned([(0,torch.tensor([-7.,6.],dtype=x.dtype),
                torch.tensor([-1.,1.],dtype=x.dtype))],previous_generation=n,next_generation=n2)
            self.assertEqual(mask,1)
            d=s.query_owned(current_generation=n2,tolerance=1e-8)
            self.assertLessEqual(abs(d["score"]-16.),d["error_upper"])
            self.assertEqual(set(d["opened"]),{0,2})

    def test_future_pair_cut_from_owned_source(self):
        from models.x369_persistent_spectral_session import NativeSpectralSession
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR owned session binary required")
        g=("01"*32,"02"*32,1,2);n=(*g[:2],2,3)
        x=torch.arange(1,9,dtype=torch.float64)
        w=torch.tensor([0.,0.,0.,0.,1e-100,0.,0.,-0.],dtype=x.dtype)
        actor=[12,5,2,3,0,1,6,7]
        with NativeSpectralSession(x,w,generation=g,executable=exe,owned=True) as s:
            self.assertIsNone(s.future_owned(current_generation=g,actors=[actor],pair_budget=1))
            d=s.future_owned(current_generation=g,actors=[actor],pair_budget=2)
            self.assertEqual((d["mandatory_mask"],d["retained_mask"],d["backward_rounds"]),(4,5,1))
            self.assertEqual(d["packets"],{0:(1.,2.),2:(5.,6.)})
            s.transport_owned(actor,previous_generation=g,next_generation=n)
            d=s.future_owned(current_generation=n,actors=[actor],pair_budget=2)
            self.assertEqual(d["mandatory_mask"],1)
            self.assertEqual(d["packets"],{0:(-5.,6.),2:(1.,2.)})
            with self.assertRaises(EOFError):
                s.future_owned(current_generation=g,actors=[actor],pair_budget=2)

    def test_future_response_wide_packet(self):
        from models.x369_persistent_spectral_session import NativeSpectralSession
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR owned session binary required")
        g=("01"*32,"02"*32,1,2)
        x=torch.arange(8192,dtype=torch.float64)
        w=torch.zeros_like(x);w[4]=1.
        with NativeSpectralSession(x,w,generation=g,executable=exe,owned=True) as s:
            d=s.future_owned(current_generation=g,actors=[],pair_budget=1)
            self.assertEqual(d["retained_mask"],4)
            self.assertEqual(d["packets"][2],tuple(x.reshape(-1,8)[:,4:6].flatten().tolist()))

    def test_future_word_fixed_consumer_adjoint(self):
        from models.x369_persistent_spectral_session import NativeSpectralSession
        exe=os.environ.get("SL_SPECTRAL_SESSION_BIN")
        if not exe:self.skipTest("explicit native SLR owned session binary required")
        g=("01"*32,"02"*32,1,2)
        x=torch.arange(1,9,dtype=torch.float64)
        w=torch.tensor([0.,0.,0.,0.,2.,-3.,0.,0.],dtype=x.dtype)
        actor=[12,5,2,3,0,1,6,7]
        with NativeSpectralSession(x,w,generation=g,executable=exe,owned=True) as s:
            d=s.future_owned(current_generation=g,actors=[actor],pair_budget=2,word=[0])
            self.assertEqual(d["packets"],{0:(-5.,6.),2:(1.,2.)})
            self.assertEqual(d["adjoint_packets"],{0:(2.,-3.),2:(-0.,0.)})
            self.assertEqual(2*d["packets"][2][0]-3*d["packets"][2][1],
                             d["adjoint_packets"][0][0]+2*d["adjoint_packets"][0][1])
            self.assertIsNone(s.future_owned(current_generation=g,actors=[actor],pair_budget=1,word=[0]))
            d=s.future_owned(current_generation=g,actors=[actor],pair_budget=2,word=[])
            self.assertEqual(d["packets"],{0:(1.,2.),2:(5.,6.)})

if __name__=="__main__":unittest.main()
