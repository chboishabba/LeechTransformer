"""CPU-only exact transition policy rejection controls."""
import copy,unittest
from pathlib import Path
from scripts.x369_queue_transition import *
class Transition(unittest.TestCase):
    def setUp(self):
        self.old=dict(source_head=ORIGINAL,batch=64,recurrent_executor="factored_bmm",min_training_tok_s=900,
            seed=42,steps=256,chunk_steps=8,initialization="warm",learning_rate=.01,
            tokenizer={"path":"/tok","sha256":"a"},train_ids={"path":"/train","sha256":"b"},
            dev_ids={"path":"/dev","sha256":"c"},teacher={"path":"/old","sha256":"d"},
            spv_forward=dict(kind="resident_ar_consumer_cut_v2",core_head=OLD_CORE,core_root="/oldcore",
                tile_tokens=16,port_mode="parallel2",device_index=0,allocation_bytes=100,combined_budget_bytes=200))
        self.new=construct_spec(self.old,"new",{},Path("/parent"),
            dict(run="/parent",step=8,registration_sha256="r",receipt_sha256="q"),
            Path("/oldspec"),"s","/core","uninterrupted")
    def test_both_arms(self):
        validate_spec(self.old,self.new)
        s=copy.deepcopy(self.new);s["queue_transition"]["variant"]="split";s["chunk_steps"]=4
        validate_spec(self.old,s)
    def test_rejects_changed_settings(self):
        for key,value in (("batch",32),("steps",64),("seed",43),("learning_rate",.02),
                          ("min_training_tok_s",0),("unreviewed",True),("chunk_steps",16)):
            s=copy.deepcopy(self.new);s[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_spec(self.old,s)
    def test_rejects_backend_and_parent_tamper(self):
        for key,value in (("tile_tokens",8),("port_mode","serial"),("core_head",OLD_CORE),("allocation_bytes",101)):
            s=copy.deepcopy(self.new);s["spv_forward"][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_spec(self.old,s)
        for key,value in (("step",0),("run","/other")):
            s=copy.deepcopy(self.new);s["continuation"][key]=value
            with self.assertRaises(ValueError):validate_spec(self.old,s)
        s=copy.deepcopy(self.new);s["train_ids"]["sha256"]="other"
        with self.assertRaises(ValueError):validate_spec(self.old,s)
    def test_source_delta(self):
        old=dict(head=ORIGINAL,files={k:"old" for k in CHANGED}|{"models/model.py":"stable"})
        src=dict(head="new",files={k:"new" for k in CHANGED|ADDED}|{"models/model.py":"stable"})
        check_source_delta(old,src)
        src["files"]["models/model.py"]="bad"
        with self.assertRaises(ValueError):check_source_delta(old,src)

    def test_both_incident_boots_refused(self):
        self.assertTrue(failed_boot(FAILED_BOOT))
        self.assertTrue(failed_boot(FAILED_BOOT,allow_timeout_setup_requal=True))
        self.assertTrue(failed_boot("2708a364-abcd"))
        self.assertFalse(failed_boot("2708a364-abcd",allow_timeout_setup_requal=True))
        self.assertFalse(failed_boot("another-boot"))

    def test_presubmission_timeout_requalification(self):
        import hashlib,json,tempfile
        from unittest import mock
        from scripts import x369_device_lease as dl
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);dev="0000:01:00.0";b="2708a364-cab5-417b-9c46-b773599dddd1"
            boot_dir=root/"new-boot-1";boot_dir.mkdir()
            (boot_dir/"kernel.jsonl").write_text('{"MESSAGE":"Linux version 7.3"}\n')
            ksha=hashlib.sha256((boot_dir/"kernel.jsonl").read_bytes()).hexdigest()
            rec=dict(schema="gfx803.new-boot-operational.v1",device=dev,boot_id=b,
                operational_candidate=True,physical_retirement_certified=False,
                recovery_admitted=False,operator_residual_state_risk_accepted=True,
                power_removal_verified=False,hardware_generation=None,gpu_commands=0,
                journal_sha256=ksha)
            rec_path=boot_dir/"receipt.json";rec_path.write_text(json.dumps(rec))
            rsha=hashlib.sha256(rec_path.read_bytes()).hexdigest()
            lease=dl.Lease(root,dev,b)
            state=dict(schema="x369.device-lease.v1",status="blocked",device=dev,boot_id=b,
                pid=999999,attempt_id="a1",stage="hip.model_upload.end",exit_returncode=-9,
                exit_observed_ns=12345,physical_retirement_certified=False,
                requires_passive_observer=True,
                cold_boot_receipt=dict(path=str(rec_path),sha256=rsha,
                    checker_head=dl.NEW_BOOT_CHECKER_HEAD,checker_blob=dl.NEW_BOOT_CHECKER_BLOB),
                kernel_observation=dict(complete=True,end_cursor="c1",fault_lines=[],
                    observer_session_id="obs1",coredump_info=dict(returncode=1)))
            lease.state.write_text(json.dumps(state))
            sidecar=root/"supervisor-fault-deadbeef.json"
            sidecar.write_text(json.dumps(dict(schema="x369.supervisor-fault.v1",device=dev,
                boot_id=b,pid=999999,reason="termination_required",deadline_exceeded=True,
                physical_retirement_certified=False)))
            with self.assertRaises(ValueError):
                lease.requalify_presubmission_timeout(accept_sigkill_teardown_risk=False)
            with mock.patch.object(dl,"kernel_full_boot",return_value=dict(complete=True,rows=10,end_cursor="c2")), \
                 mock.patch.object(dl,"kernel_since",return_value=dict(complete=True,cursor="c1",end_cursor="c2",rows=0,fault_lines=[])):
                out=lease.requalify_presubmission_timeout(accept_sigkill_teardown_risk=True,
                    proc_root=root/"no_proc",kfd_proc_root=root/"no_kfd",pci_root=root/"no_pci")
            self.assertEqual(out["status"],"complete")
            self.assertTrue(out["setup_only_requalified"])
            self.assertFalse(out["physical_retirement_certified"])
            self.assertFalse(sidecar.exists())
            archived=list(root.glob("same-boot-timeout-requal-*/original-supervisor-fault.json"))
            self.assertEqual(len(archived),1)
