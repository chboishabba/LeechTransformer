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


class GenerationLineage(unittest.TestCase):
    """Exercise actual registration and campaign-scope owners without a GPU."""
    def test_credit_generation_campaign_chain(self):
        import json
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from scripts.x369_packed_display_execution import generation_scope, campaign_scope
        from scripts.x369_packed_display_plan import sha
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);credit=root/"credit";credit.mkdir();(credit/"checkpoint").mkdir()
            cp=credit/"checkpoint"/"credit_00000256.x369";cp.write_bytes(b"fixture")
            table=credit/"gpu-credit.u32";table.write_bytes(bytes(2268))
            state=root/"state.json";state.write_bytes(b"credit-return")
            local=SimpleNamespace(state=state,boot_id="boot")
            def write(path,q):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(q,sort_keys=True))
                return sha(path)
            def evidence(out):
                return dict(display_sha256=write(out/"display-progress.json",dict(positive_during=True,positive_after=True)),
                    runtime_sha256=write(out/"display-runtime.json",{}),observer_id="obs",
                    observer_finish_sha256=write(out/"runtime/observer_obs/finish.json",{}))
            identity=dict(source_head="source",core_head="core",prepared_sha256="prepared",boot_id="boot")
            diag=dict(checkpoint=cp.name,checkpoint_sha256=sha(cp),table_sha256=sha(table),
                windows=256,full_table_parity=True,native_device_execution=True)
            c=dict(schema="x369.packed-display-accepted.v1",**identity,**evidence(credit),
                lease_sha256=sha(state),diagnostic_sha256=write(credit/"credit-diagnostic.json",diag),
                checkpoint_sha256=sha(cp),table_sha256=sha(table),windows=256,campaign_minutes=0)
            credit_pin=write(credit/"display-accepted.json",c)
            a=SimpleNamespace(core_head="core",generation_prepared_sha256="prepared",
                generation_checkpoint_sha256=sha(cp),generation_prompt=[1,2],generation_steps=32,
                credit_prepared_sha256="prepared",credit_windows=1024,credit_campaign_minutes=5,
                credit_campaign_prior=credit,credit_campaign_prior_sha256=credit_pin,
                credit_campaign_generation_prior=None,credit_campaign_generation_prior_sha256=None)
            self.assertEqual(generation_scope(a,local,"source",cp)["credit_acceptance_sha256"],credit_pin)
            self.assertEqual(campaign_scope(a,local,"source")["start"],256)
            state.write_bytes(b"generation-return")
            with self.assertRaises(ValueError):generation_scope(a,local,"source",cp)
            with self.assertRaises(ValueError):campaign_scope(a,local,"source")
            generation=root/"generation";generation.mkdir()
            d=dict(checkpoint_sha256=sha(cp),native_device_execution=True,output_parity=True,history_parity=True)
            g=dict(schema="x369.packed-display-generation-accepted.v1",**identity,**evidence(generation),
                lease_sha256=sha(state),credit_prior=str(credit),credit_acceptance_sha256=credit_pin,
                checkpoint_sha256=sha(cp),diagnostic_sha256=write(generation/"generation-diagnostic.json",d))
            receipt=generation/"display-generation-accepted.json"
            a.credit_campaign_generation_prior=generation
            a.credit_campaign_generation_prior_sha256=write(receipt,g)
            scope=campaign_scope(a,local,"source")
            self.assertEqual((scope["start"],scope["first_end"],scope["max_windows"]),(256,512,1024))
            self.assertEqual(scope["generation_bridge"]["checkpoint_sha256"],sha(cp))
            a.credit_campaign_generation_prior_sha256=write(receipt,dict(g,credit_acceptance_sha256="wrong"))
            with self.assertRaises(ValueError):campaign_scope(a,local,"source")
            a.credit_campaign_generation_prior_sha256=write(receipt,g)
            cp.write_bytes(b"changed")
            with self.assertRaises(ValueError):campaign_scope(a,local,"source")


class OneShotBenchmarkScope(unittest.TestCase):
    def test_no_campaign_or_new_lineage(self):
        from types import SimpleNamespace
        from scripts.x369_packed_display_execution import campaign_scope
        a=SimpleNamespace(credit_one_shot=True,credit_windows=131072)
        self.assertEqual(campaign_scope(a,None,"source"),dict(minutes=0,kind="one-shot-benchmark",
            start=0,max_windows=131072,first_end=131072,prior=None))
        a.credit_one_shot=False
        with self.assertRaises(ValueError):campaign_scope(a,None,"source")
        a.credit_one_shot=True
        for field,value in (("credit_windows",1_000_001),("credit_campaign_minutes",5),
                ("credit_campaign_prior","old"),("credit_campaign_generation_prior_sha256","old")):
            b=SimpleNamespace(**dict(vars(a),**{field:value}))
            with self.assertRaises(ValueError):campaign_scope(b,None,"source")
