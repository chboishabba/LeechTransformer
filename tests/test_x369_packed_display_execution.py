"""CPU-only policy controls; no device, no actual desktop observation."""
import unittest
from scripts.x369_packed_display_execution import engine_rows,delta,require_new_host_gate

class PackedDisplayExecution(unittest.TestCase):
    def test_engine_client_identity(self):
        raw="drm-driver: amdgpu\ndrm-pdev: 0000:01:00.0\ndrm-client-id: 5\ndrm-engine-gfx: 123 ns\n"
        self.assertEqual(engine_rows(raw,"0000:01:00.0"),("5",123))
        self.assertIsNone(engine_rows(raw,"0000:02:00.0"))
        self.assertIsNone(engine_rows(raw.replace("123 ns","123 ms"),"0000:01:00.0"))
    def test_monotone_same_client(self):
        a=dict(session="1",pid="5",generation="1",device="0000:01:00.0",counters={"5":10},monotonic_ns=20)
        b=dict(a,counters={"5":17},monotonic_ns=21)
        self.assertEqual(delta(a,b),7)
        for v in (dict(b,pid="6"),dict(b,generation="2"),dict(b,counters={"5":9}),
            dict(b,counters={"6":17}),dict(b,monotonic_ns=19)):
            with self.assertRaises(ValueError):delta(a,v)
    def test_old_acceptance_cannot_authorize_new_path(self):
        with self.assertRaises(ValueError):require_new_host_gate({"steps":[],"owners":{}})


class CampaignDuration(unittest.TestCase):
    def test_duration_is_not_corpus_limit(self):
        from scripts.x369_packed_display_execution import duration_disposition
        for minutes in (5,10,30):
            sec=minutes*60
            self.assertEqual(duration_disposition(minutes,sec,512,1024),
                dict(duration_completed=True,stop_reason="duration_budget"))
            self.assertEqual(duration_disposition(minutes,sec-0.001,1024,1024),
                dict(duration_completed=False,stop_reason="source_prefix_limit"))
            self.assertEqual(duration_disposition(minutes,sec,1024,1024),
                dict(duration_completed=True,stop_reason="duration_budget"))
            with self.assertRaises(ValueError):duration_disposition(minutes,sec-1,512,1024)
        for seconds in (float("nan"),float("inf"),-1):
            with self.assertRaises(ValueError):duration_disposition(5,seconds,512,1024)


class GenerationBridgeControls(unittest.TestCase):
    def test_requires_paired_explicit_generation_receipt(self):
        from types import SimpleNamespace
        from scripts.x369_packed_display_execution import generation_bridge
        a=SimpleNamespace(credit_campaign_generation_prior=None,credit_campaign_generation_prior_sha256=None)
        self.assertIsNone(generation_bridge(a,None,'source',None,'credit'))
        a.credit_campaign_generation_prior_sha256='not-paired'
        with self.assertRaises(ValueError):generation_bridge(a,None,'source',None,'credit')
