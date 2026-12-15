"""CPU-only refusal and completion tests for the device-to-generation bridge."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import x369_discovery_generation as owner
from scripts.x369_packed_display_plan import sha

class DeviceGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cp = self.root / "weld-model.x369"
        self.cp.write_bytes(b"actual model")
        self.cp.with_suffix(".credit").write_bytes(b"actual credit")
        (self.root / "discovery-quality.jsonl").write_bytes(b"quality")
        (self.root / "gpu-history-discovery.u32").write_bytes(b"device readback")
        self.host = dict(model_sha256=sha(self.cp), credit_sha256=sha(self.cp.with_suffix(".credit")),
                         development_report_sha256=sha(self.root/"discovery-quality.jsonl"))
        self.manifest = dict(training_identity="training")
        self.a = SimpleNamespace(weld_discovery_prior=self.root,
            core_head="c"*40, preflight_sha256="p", generation_prepared_sha256="s",
            weld_qualification_sha256="q", generation_checkpoint_sha256=sha(self.cp))
        self.local = SimpleNamespace(boot_id="boot", state=self.root/"lease.json")
        self.local.state.write_bytes(b"complete")
        self.q = dict(schema="x369.history-device-discovery.v1",
            status="PASS_DEVICE_HISTORY_DISCOVERY", native_device_execution=True,
            full_score_parity=True, heldout_used_for_training=False,
            counts_as_new_training=False, new_transitions=0, new_asset_groups=0,
            core_head=self.a.core_head, preflight_sha256="p", prepared_sha256="s",
            training_identity="training", parent_receipt_sha256="q",
            model_sha256=self.host["model_sha256"], credit_sha256=self.host["credit_sha256"],
            stdout_sha256=self.host["development_report_sha256"],
            table_sha256=sha(self.root/"gpu-history-discovery.u32"), packet_sha256="packet",
            source_head="a"*40, boot_id="boot", lease_sha256=sha(self.local.state), observer_id="obs")
        diag = {k:self.q[k] for k in ("model_sha256","credit_sha256","stdout_sha256",
            "table_sha256","packet_sha256","training_identity","prepared_sha256","preflight_sha256")}
        diag.update(schema="x369.resident.history-discovery.v1",native_device_execution=True,
                    full_score_parity=True,counts_as_new_training=False,source_head=self.a.core_head)
        self.write("history-discovery-diagnostic.json",diag,"diagnostic_sha256")
        self.write("display-progress.json",dict(positive_during=True,positive_after=True),"display_sha256")
        self.write("display-runtime.json",dict(graphics_compute_verified=True,driver_sha256="driver"),"runtime_sha256")
        self.write("runtime/observer_obs/finish.json",dict(session_id="obs",boot_id="boot",
            host_observation_complete=True,errors=[]),"observer_finish_sha256")
        self.seal()

    def write(self,name,value,key):
        p=self.root/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(value))
        self.q[key]=sha(p)

    def seal(self):
        p=self.root/"receipt.json"
        p.write_text(json.dumps(self.q))
        self.a.weld_discovery_prior_sha256=sha(p)

    def admit(self,cp=None):
        return owner.admit(self.a,self.host,self.manifest,cp or self.cp)

    def test_actual_checkpoint_and_current_lease(self):
        _, lineage=self.admit()
        self.assertEqual(lineage["discovery_credit_sha256"],self.host["credit_sha256"])
        with patch.object(owner.subprocess,"run",return_value=SimpleNamespace(returncode=0)):
            self.assertEqual(owner.current(self.a,self.local,"b"*40,self.host,self.manifest,self.cp),lineage)
            self.local.state.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                owner.current(self.a,self.local,"b"*40,self.host,self.manifest,self.cp)

    def test_reject_source_generation_mismatch(self):
        with patch.object(owner.subprocess,"run",return_value=SimpleNamespace(returncode=1)):
            with self.assertRaises(ValueError):
                owner.current(self.a,self.local,"b"*40,self.host,self.manifest,self.cp)

    def test_reject_mismatched_receipt_even_with_digest(self):
        for key,value in (("counts_as_new_training",True),("native_device_execution",False),
                          ("full_score_parity",False),("core_head","other"),
                          ("parent_receipt_sha256","other"),("training_identity","other"),
                          ("observer_id","../obs")):
            before=self.q[key]
            with self.subTest(key=key):
                self.q[key]=value
                self.seal()
                with self.assertRaises(ValueError):
                    self.admit()
                self.q[key]=before
                self.seal()

    def test_reject_copied_host_model(self):
        fake=self.root/"host.x369"
        fake.write_bytes(self.cp.read_bytes())
        fake.with_suffix(".credit").write_bytes(self.cp.with_suffix(".credit").read_bytes())
        with self.assertRaises(ValueError):
            self.admit(fake)

    def test_reject_tampered_files(self):
        for name in ("weld-model.x369","weld-model.credit","gpu-history-discovery.u32",
                     "discovery-quality.jsonl","history-discovery-diagnostic.json",
                     "display-progress.json","display-runtime.json","runtime/observer_obs/finish.json"):
            p=self.root/name
            before=p.read_bytes()
            with self.subTest(name=name):
                p.write_bytes(b"tampered")
                with self.assertRaises(ValueError):
                    self.admit()
                p.write_bytes(before)

    def test_reject_incomplete_observer(self):
        self.write("runtime/observer_obs/finish.json",dict(session_id="obs",boot_id="boot",
            host_observation_complete=False,errors=[]),"observer_finish_sha256")
        self.seal()
        with self.assertRaises(ValueError):
            self.admit()

    def test_continuation_after_exact_read_only_generation(self):
        parent=self.root/"parent";parent.mkdir()
        manifest_path=parent/"manifest.json"
        manifest_path.write_text(json.dumps(self.manifest))
        self.q["prepared_sha256"]=sha(manifest_path)
        diag=json.loads((self.root/"history-discovery-diagnostic.json").read_text())
        diag["prepared_sha256"]=self.q["prepared_sha256"]
        self.write("history-discovery-diagnostic.json",diag,"diagnostic_sha256")
        self.seal()
        self.a.weld_parent_prepared=parent
        self.a.weld_qualification=self.root
        self.a.weld_qualification_sha256=self.a.weld_discovery_prior_sha256
        with patch.object(owner.subprocess,"run",return_value=SimpleNamespace(returncode=0)):
            self.assertEqual(owner.continuation_predecessor(self.a,self.local,"b"*40,self.cp)["discovery_receipt_sha256"],
                             self.a.weld_qualification_sha256)
            self.local.state.write_bytes(b"generation completed")
            with self.assertRaises(ValueError):
                owner.continuation_predecessor(self.a,self.local,"b"*40,self.cp)
            bridge=self.root/"generation";bridge.mkdir()
            g=dict(schema="x369.packed-display-weld-generation-accepted.v1",
                discovery_receipt_sha256=self.a.weld_qualification_sha256,discovery_prior=str(self.root),
                checkpoint_sha256=self.q["model_sha256"],core_head=self.q["core_head"],
                prepared_sha256=self.q["prepared_sha256"],boot_id=self.q["boot_id"],
                discovery_credit_sha256=self.q["credit_sha256"],source_head="b"*40,
                lease_sha256=sha(self.local.state),observer_id="gen")
            d=dict(schema="x369.resident.weld-generation.v1",checkpoint_sha256=g["checkpoint_sha256"],
                source_head=g["core_head"],prepared_sha256=g["prepared_sha256"],preflight_sha256="p",
                native_device_execution=True,output_parity=True,history_parity=True)
            for name,key,value in (
                ("generation-diagnostic.json","diagnostic_sha256",d),
                ("display-progress.json","display_sha256",dict(positive_during=True,positive_after=True)),
                ("display-runtime.json","runtime_sha256",dict(graphics_compute_verified=True,driver_sha256="driver")),
                ("runtime/observer_gen/finish.json","observer_finish_sha256",
                    dict(session_id="gen",boot_id="boot",host_observation_complete=True,errors=[]))):
                f=bridge/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(value));g[key]=sha(f)
            f=bridge/"display-weld-generation-accepted.json"
            self.a.weld_generation_prior=bridge
            def seal_bridge():
                f.write_text(json.dumps(g))
                self.a.weld_generation_prior_sha256=sha(f)
            seal_bridge()
            result=owner.continuation_predecessor(self.a,self.local,"b"*40,self.cp)
            self.assertEqual(result["generation_receipt_sha256"],sha(f))
            for k in ("discovery_credit_sha256","discovery_receipt_sha256","checkpoint_sha256","boot_id","lease_sha256"):
                old=g[k];g[k]="wrong";seal_bridge()
                with self.assertRaises(ValueError):
                    owner.continuation_predecessor(self.a,self.local,"b"*40,self.cp)
                g[k]=old;seal_bridge()

    def test_two_read_only_returns_and_post_child_publication(self):
        with patch.object(owner.subprocess,"run",return_value=SimpleNamespace(returncode=0)):
            q,lineage=self.admit()
            self.assertEqual(owner.generation_publication_predecessor(self.a,q,lineage,lineage,
                q["lease_sha256"],"boot"),lineage)
            def make_return(i,previous):
                bridge=self.root/f"generation-{i}";bridge.mkdir()
                self.local.state.write_bytes(f"completed {i}".encode())
                g=dict(schema="x369.packed-display-weld-generation-accepted.v1",
                    discovery_receipt_sha256=lineage["discovery_receipt_sha256"],
                    discovery_prior=lineage["discovery_prior"],checkpoint_sha256=q["model_sha256"],
                    core_head=q["core_head"],prepared_sha256=q["prepared_sha256"],boot_id=q["boot_id"],
                    discovery_credit_sha256=q["credit_sha256"],source_head="b"*40,
                    lease_sha256=sha(self.local.state),observer_id="gen")
                if previous is not None:g.update(previous)
                d=dict(schema="x369.resident.weld-generation.v1",checkpoint_sha256=g["checkpoint_sha256"],
                    source_head=g["core_head"],prepared_sha256=g["prepared_sha256"],preflight_sha256="p",
                    native_device_execution=True,output_parity=True,history_parity=True)
                for name,key,value in (
                    ("generation-diagnostic.json","diagnostic_sha256",d),
                    ("display-progress.json","display_sha256",dict(positive_during=True,positive_after=True)),
                    ("display-runtime.json","runtime_sha256",dict(graphics_compute_verified=True,driver_sha256="driver")),
                    ("runtime/observer_gen/finish.json","observer_finish_sha256",
                        dict(session_id="gen",boot_id="boot",host_observation_complete=True,errors=[]))):
                    f=bridge/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(value));g[key]=sha(f)
                f=bridge/"display-weld-generation-accepted.json";f.write_text(json.dumps(g))
                return bridge,sha(f),g
            old=None
            for i in (1,2):
                bridge,pin,g=make_return(i,old)
                self.a.weld_generation_prior=bridge;self.a.weld_generation_prior_sha256=pin
                w=owner.current(self.a,self.local,"b"*40,self.host,self.manifest,self.cp)
                self.assertEqual(w["generation_receipt_sha256"],pin)
                self.assertEqual(w["discovery_receipt_sha256"],self.a.weld_discovery_prior_sha256)
                registered=sha(self.local.state)
                self.local.state.write_bytes(b"next child independently returned")
                self.assertEqual(owner.generation_publication_predecessor(self.a,q,lineage,w,registered,"boot"),w)
                for bad_work,bad_lease,bad_boot in ((lineage,registered,"boot"),(w,"wrong","boot"),(w,registered,"wrong")):
                    with self.assertRaises(ValueError):owner.generation_publication_predecessor(self.a,q,lineage,bad_work,bad_lease,bad_boot)
                with self.assertRaises(ValueError):owner.current(self.a,self.local,"b"*40,self.host,self.manifest,self.cp)
                old=dict(generation_prior=str(bridge),generation_receipt_sha256=pin)
            self.a.weld_generation_prior_sha256=None
            with self.assertRaises(ValueError):owner.current(self.a,self.local,"b"*40,self.host,self.manifest,self.cp)
            self.a.weld_generation_prior_sha256=pin
            (bridge/"generation-diagnostic.json").write_text("{}")
            with self.assertRaises(ValueError):owner.generation_publication_predecessor(self.a,q,lineage,w,registered,"boot")

    def test_extended_device_checkpoint_is_not_host_copy(self):
        self.a.weld_parent_prepared=self.root/"parent"
        self.manifest["extension"]=dict(new_transitions=1000,new_asset_groups=2,delta_sha256="delta")
        self.q.update(counts_as_new_training=True,new_transitions=1000,new_asset_groups=2,
                      delta_sha256="delta",parent_device_receipt_sha256="q")
        diag=json.loads((self.root/"history-discovery-diagnostic.json").read_text())
        diag.update(counts_as_new_training=True,new_transitions=1000,new_asset_groups=2)
        self.write("history-discovery-diagnostic.json",diag,"diagnostic_sha256")
        self.seal()
        # The newly learned checkpoint is allowed to differ from its parent.
        self.host["model_sha256"]="old-model"
        self.assertTrue(self.admit()[0]["counts_as_new_training"])
        self.q["new_transitions"]=1001
        self.seal()
        with self.assertRaises(ValueError):
            self.admit()

    def test_bounded_training_rate_counts_only_new_targets(self):
        d=dict(counts_as_new_training=True,new_transitions=9000,
               native_device_execution=True,full_score_parity=True,end_to_end_seconds=10,
               weighted_rows=9000000)
        r=owner.training_completion(d,9000)
        self.assertEqual(r["new_target_tokens_per_second"],900)
        self.assertTrue(r["bounded_rate_pass"])
        self.assertFalse(r["sustained_training_qualified"])
        with self.assertRaises(ValueError):
            owner.training_completion(d,9000000)
        d["counts_as_new_training"]=False
        with self.assertRaises(ValueError):
            owner.training_completion(d,9000)

    def test_completion_separates_parity_and_speed(self):
        def diag(n=128,wall=100,invalid=False):
            return dict(generated=list(range(n)),requested_steps=128,generated_tokens=n,
                invalid_readout_stop=invalid,native_device_execution=True,output_parity=True,
                history_parity=True,submit_to_fence_ms=50,wall_ms=wall,
                end_to_end_seconds=1,actual_generated_tokens_per_second=n/.05,
                resident_wall_tokens_per_second=n/(wall/1000))
        good=owner.completion(diag(),128,2048)
        self.assertTrue(good["bounded_example_pass"])
        self.assertEqual(good["resident_tokens_per_second"],1280)
        self.assertFalse(good["sustained_training_qualified"])
        self.assertFalse(owner.completion(diag(6,1,True),128,2048)["bounded_example_pass"])
        self.assertFalse(owner.completion(diag(wall=200),128,2048)["bounded_example_pass"])
        self.assertFalse(owner.completion(diag(invalid=True),128,2048)["bounded_example_pass"])
        bad=diag();bad["generated"][0]=2048
        with self.assertRaises(ValueError):owner.completion(bad,128,2048)
        bad=diag();bad["resident_wall_tokens_per_second"]=99999
        with self.assertRaises(ValueError):owner.completion(bad,128,2048)

if __name__ == "__main__":
    unittest.main()
