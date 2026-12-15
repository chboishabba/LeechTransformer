"""CPU-only: no sudo or GPU."""
from pathlib import Path
import tempfile
import unittest
from scripts import x369_kwin_fdinfo_helper as h
from scripts.x369_packed_display_execution import validate_counter_reply,delta

class KWinCounterHelper(unittest.TestCase):
    def test_fixed_session_protocol(self):
        import os,threading
        from io import BytesIO
        r,w=os.pipe()
        sink=BytesIO();calls=[]
        with os.fdopen(r,"rb",buffering=0) as inp:
            os.write(w,b"rr");os.close(w)
            h.serve(lambda:(calls.append(1) or {"count":len(calls)}),inp,sink,seconds=1)
        self.assertEqual(sink.getvalue(),b'{"count": 1}\n{"count": 2}\n')
        r,w=os.pipe()
        with os.fdopen(r,"rb",buffering=0) as inp:
            os.write(w,b"x");os.close(w)
            with self.assertRaises(ValueError):h.serve(lambda:self.fail("unexpected access"),inp,BytesIO(),seconds=1)
    def test_reply(self):
        d="0000:01:00.0"
        q=dict(schema="x369.kwin-counter-read.v1",pid="1965",uid=1000,generation="123",
               device=d,counters={"5":7})
        self.assertEqual(validate_counter_reply(q,"1965","123",d,1000),{"5":7})
        for change in (dict(uid=0),dict(uid=True),dict(pid="42"),dict(generation="124"),
                       dict(device="0000:02:00.0"),dict(counters={"5":True}),dict(counters={"5":-1})):
            with self.assertRaises(ValueError):
                validate_counter_reply(dict(q,**change),"1965","123",d,1000)

    def test_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc=Path(tmp);p=proc/"1965";p.mkdir();(p/"fdinfo").mkdir()
            exe=proc/"kwin_wayland";exe.touch();(p/"exe").symlink_to(exe)
            (p/"comm").write_text("kwin_wayland\n")
            (p/"status").write_text("Uid:\t1000\t1000\t1000\t1000\n")
            (p/"stat").write_text("1965 (kwin_wayland) "+" ".join(["0"]*19+["123"]))
            raw="drm-driver: amdgpu\ndrm-pdev: 0000:01:00.0\ndrm-client-id: 5\ndrm-engine-gfx: 12 ns\npos: 99\n"
            (p/"fdinfo/3").write_text(raw)
            (p/"fdinfo/4").write_text(raw.replace("12 ns","15 ns"))
            (p/"fdinfo/5").write_text(raw.replace("01:00.0","02:00.0"))
            args=(proc,"1965",1000,"123","0000:01:00.0",exe)
            self.assertEqual(h.collect(*args)["counters"],{"5":15})
            for bad in (("1965",1001,"123"),("1965",1000,"124"),("../1965",1000,"123"),("1965",0,"123")):
                with self.assertRaises(ValueError):h.collect(proc,*bad,"0000:01:00.0",exe)

    def test_reader_change(self):
        a=dict(session="1",pid="5",generation="1",device="0000:01:00.0",
               counters={"5":10},monotonic_ns=20,counter_reader="direct")
        with self.assertRaises(ValueError):
            delta(a,dict(a,counter_reader="sudo:other",monotonic_ns=21))
