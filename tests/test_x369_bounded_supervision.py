"""CPU-only regression sources; no GPU or physical recovery qualification."""
import subprocess,tempfile,unittest,json
from pathlib import Path
from unittest.mock import Mock,patch
from scripts.x369_device_lease import Lease,terminate_bounded,begin_supervision,kernel_cursor,kernel_since,require_cleanup
from scripts.x369_runtime_metrics import ChildMonitor

class BoundedSupervision(unittest.TestCase):
    def test_existing_cold_boot_eligibility_is_read_only(self):
        from scripts.x369_device_lease import COLD_BOOT_CHECKER_HEAD,COLD_BOOT_CHECKER_BLOB,sha
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            journal=lease.root/"kernel.jsonl";journal.write_text("observed")
            receipt=lease.root/"receipt.json"
            receipt.write_text(json.dumps(dict(schema="gfx803.cold-boot-operational.v1",
                device="device",boot_id="boot",operator_cold_power_cycle_confirmed=True,
                operational_candidate=True,physical_retirement_certified=False,
                recovery_admitted=False,journal_sha256=sha(journal))))
            with lease.lock():
                lease.arm();pid=lease.row["pid"];lease.finish()
            with lease.lock(check=False):
                lease.observe_exit(pid,0,None,dict(complete=True,fault_lines=[],end_cursor="old"))
                lease.row.update(requires_passive_observer=True,cold_boot_receipt=dict(
                    checker_head=COLD_BOOT_CHECKER_HEAD,checker_blob=COLD_BOOT_CHECKER_BLOB,
                    path=str(receipt),sha256=sha(receipt)))
                lease.persist()
                before=lease.state.read_bytes()
                self.assertEqual(lease.check_current_cold_boot()["status"],"complete")
                self.assertEqual(lease.state.read_bytes(),before)
                journal.write_text("changed")
                with self.assertRaises(ValueError):lease.check_current_cold_boot()
                journal.write_text("observed")
                lease.row["status"]="blocked";lease.persist()
                with self.assertRaises(ValueError):lease.check_current_cold_boot()

    def test_new_boot_receipt_scope_and_continuation(self):
        from scripts.x369_device_lease import (
            NEW_BOOT_CHECKER_HEAD,NEW_BOOT_CHECKER_BLOB,COLD_BOOT_CHECKER_HEAD,
            operational_boot_scope,sha)
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot-new")
            journal=lease.root/"kernel.jsonl";journal.write_text("observed")
            receipt=lease.root/"receipt.json"
            q=dict(schema="gfx803.new-boot-operational.v1",
                device="device",boot_id="boot-new",
                operator_residual_state_risk_accepted=True,power_removal_verified=False,
                hardware_generation=None,gpu_commands=0,operational_candidate=True,
                physical_retirement_certified=False,recovery_admitted=False,
                journal_sha256=sha(journal))
            self.assertTrue(operational_boot_scope(q,NEW_BOOT_CHECKER_HEAD))
            self.assertFalse(operational_boot_scope(q,COLD_BOOT_CHECKER_HEAD))
            for fields in (dict(power_removal_verified=True),
                           dict(operator_residual_state_risk_accepted=False),
                           dict(hardware_generation=1),dict(gpu_commands=1)):
                self.assertFalse(operational_boot_scope(dict(q,**fields),NEW_BOOT_CHECKER_HEAD))
            receipt.write_text(json.dumps(q))
            with lease.lock():
                lease.arm();pid=lease.row["pid"];lease.finish()
            with lease.lock(check=False):
                lease.observe_exit(pid,0,None,dict(complete=True,fault_lines=[],end_cursor="old"))
                lease.row.update(requires_passive_observer=True,cold_boot_receipt=dict(
                    checker_head=NEW_BOOT_CHECKER_HEAD,checker_blob=NEW_BOOT_CHECKER_BLOB,
                    path=str(receipt),sha256=sha(receipt)))
                lease.persist()
                before=lease.state.read_bytes()
                self.assertEqual(lease.check_current_cold_boot()["status"],"complete")
                self.assertEqual(lease.state.read_bytes(),before)
                with self.assertRaises(ValueError):
                    Lease(lease.root,"device","another-boot").check_current_cold_boot()
                journal.write_text("changed")
                with self.assertRaises(ValueError):lease.check_current_cold_boot()

    def test_new_boot_refuses_missing_inventory_and_same_boot(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot-new")
            evidence=lease.root/"evidence";evidence.write_text("incident")
            with patch("scripts.x369_device_lease.subprocess.run") as run:
                with self.assertRaisesRegex(ValueError,"retained lease"):
                    lease.admit_cold_boot(Path(tmp),evidence,"boot-old",new_boot=True)
                lease.adopt_fault(evidence,"boot-new")
                with self.assertRaises(ValueError):
                    lease.admit_cold_boot(Path(tmp),evidence,"boot-old",new_boot=True)
                run.assert_not_called()
            self.assertEqual(lease.read()["status"],"blocked")

    def test_specific_numerical_refusal_is_not_hardware_admission_or_gate_pass(self):
        class RetainedRouteBaselineRefusal(ValueError):
            pass
        for rc,observed,faults,sidecar,qualified in (
            (1,True,[],False,True),(1,False,[],False,False),
            (1,True,["GPU reset"],False,False),(1,True,[],True,False),
            (-6,True,[],False,False)):
            with tempfile.TemporaryDirectory() as tmp:
                lease=Lease(Path(tmp),"device","boot")
                lease.arm()
                lease.row["requires_passive_observer"]=True
                error=RetainedRouteBaselineRefusal("fixture")
                lease.record_retained_route_refusal(error,{"flag_counts":{"16":1}})
                lease.finish(error)
                self.assertEqual(lease.read()["status"],"numerical_guard_returned")
                if sidecar:(lease.root/"supervisor-fault-fixture.json").write_text("{}")
                journal=dict(complete=observed,fault_lines=faults,observer_session_id="session")
                if qualified:
                    lease.observe_exit(lease.row["pid"],rc,None,journal)
                    self.assertEqual(lease.read()["status"],"complete")
                    self.assertEqual(lease.read()["workload_disposition"],"numerical_guard_refused")
                    self.assertFalse(lease.read()["numerical_guard_receipt"]["gate_passed"])
                    self.assertFalse(lease.read()["physical_retirement_certified"])
                else:
                    with self.assertRaises(ValueError):
                        lease.observe_exit(lease.row["pid"],rc,None,journal)
                    self.assertEqual(lease.read()["status"],"blocked")

    def test_arbitrary_value_error_does_not_become_clean_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            lease.arm()
            error=ValueError("arbitrary")
            with self.assertRaises(ValueError):
                lease.record_retained_route_refusal(error,{"flag_counts":{"16":1}})
            lease.finish(error)
            self.assertEqual(lease.read()["status"],"blocked")

    def test_headless_admission_refuses_display_manager_and_graphical_session(self):
        from scripts.x369_headless_admission import snapshot
        with patch("scripts.x369_headless_admission.query",return_value="active"):
            with self.assertRaisesRegex(ValueError,"display-manager"):snapshot("device")
        with patch("scripts.x369_headless_admission.query",side_effect=["inactive","1 user","wayland"]):
            with self.assertRaisesRegex(ValueError,"graphical session"):snapshot("device")

    def test_headless_admission_refuses_visible_clients(self):
        from scripts.x369_headless_admission import snapshot,admit
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);proc=root/"proc";proc.mkdir()
            drm=root/"sys/bus/pci/devices/device/drm";drm.mkdir(parents=True)
            (drm/"card1").mkdir()
            dev=root/"dev";(dev/"dri").mkdir(parents=True)
            (dev/"dri/card1").symlink_to("/dev/null")
            (dev/"kfd").symlink_to("/dev/zero")
            with patch("scripts.x369_headless_admission.query",side_effect=["inactive",""]):
                clean=snapshot("device",proc,root/"sys",dev)
            self.assertEqual(clean["visible_gpu_clients"],[])
            pid=proc/"123";pid.mkdir();(pid/"comm").write_text("plasmashell")
            (pid/"fd").mkdir();(pid/"fd/5").symlink_to("/dev/null")
            with patch("scripts.x369_headless_admission.query",side_effect=["inactive",""]):
                busy=snapshot("device",proc,root/"sys",dev)
            self.assertEqual(busy["desktop"][0]["comm"],"plasmashell")
            self.assertEqual(busy["visible_gpu_clients"][0]["pid"],123)
            with patch("scripts.x369_headless_admission.snapshot",return_value=busy):
                with self.assertRaisesRegex(ValueError,"GPU still shared"):admit("device")

    def test_headless_supervisor_refuses_before_spawn(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            with patch.dict("os.environ",{"X369_REQUIRE_HEADLESS":"1"}), \
                 patch("scripts.x369_device_lease.local_lease",return_value=lease), \
                 patch("scripts.x369_device_lease.kernel_cursor",return_value="cursor"), \
                 patch("scripts.x369_device_lease.GATE_OBSERVER",Mock()), \
                 patch("scripts.x369_headless_admission.admit",side_effect=ValueError("GPU still shared")):
                with self.assertRaisesRegex(ValueError,"GPU still shared"):begin_supervision()
            self.assertIsNone(lease.read())

    def test_unreaped_child_keeps_independent_latch(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            p=Mock(pid=123)
            p.poll.return_value=None
            p.wait.side_effect=subprocess.TimeoutExpired("child",2)
            with patch("scripts.x369_device_lease.local_lease",return_value=lease):
                with self.assertRaises(subprocess.TimeoutExpired):
                    terminate_bounded(p,(None,"cursor"))
            p.wait.assert_called_once_with(timeout=2.0)
            p.kill.assert_called_once()
            self.assertEqual(len(list(lease.root.glob("supervisor-fault-*.json"))),1)
            with self.assertRaisesRegex(ValueError,"supervisor fault"):
                lease.check()
    def test_inter_child_reset_blocks_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            with lease.lock():
                lease.arm();pid=lease.row["pid"];lease.finish()
            with lease.lock(check=False):
                lease.observe_exit(pid,0,None,dict(complete=True,fault_lines=[],end_cursor="old"))
            with patch("scripts.x369_device_lease.local_lease",return_value=lease), \
                 patch("scripts.x369_device_lease.kernel_since",return_value=dict(complete=True,fault_lines=["GPU reset"],end_cursor="new")):
                with self.assertRaisesRegex(ValueError,"inter-child journal"):
                    begin_supervision()
            self.assertEqual(lease.read()["status"],"blocked")
    def test_cursor_loss_refuses(self):
        q=Mock(stdout='{"__CURSOR":"different","MESSAGE":"unrelated"}\n')
        with patch("scripts.x369_device_lease.subprocess.run",return_value=q):
            with self.assertRaisesRegex(ValueError,"cursor not reopened"):
                kernel_since("old")
    def test_kernel_journal_reads_have_bounded_cold_cache_allowance(self):
        q=Mock(stdout='{"__CURSOR":"old","MESSAGE":"initialization"}\n')
        with patch("scripts.x369_device_lease.subprocess.run",return_value=q) as run:
            self.assertEqual(kernel_cursor(),"old")
            self.assertEqual(kernel_since("old")["end_cursor"],"old")
            self.assertEqual(run.call_count,2)
            for call in run.call_args_list:
                self.assertEqual(call.kwargs["timeout"],20)
                self.assertTrue(call.kwargs["check"])
    def test_kernel_journal_timeout_is_not_admission(self):
        with patch("scripts.x369_device_lease.subprocess.run",
                   side_effect=subprocess.TimeoutExpired("journalctl",20)):
            with self.assertRaises(subprocess.TimeoutExpired):kernel_cursor()
            with self.assertRaises(subprocess.TimeoutExpired):kernel_since("old")
    def test_parent_reservation_excludes_other_supervisors(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            with patch("scripts.x369_device_lease.local_lease",return_value=lease), \
                 patch("scripts.x369_device_lease.kernel_cursor",return_value="cursor"):
                with begin_supervision():
                    # The child can obtain its separate lock.
                    with lease.lock():pass
                    with self.assertRaises(BlockingIOError):
                        begin_supervision()
                with begin_supervision():pass
    def test_cleanup_preserves_timeout(self):
        primary=subprocess.TimeoutExpired("child",90)
        require_cleanup([ValueError("device blocked")],primary)
        with self.assertRaisesRegex(ValueError,"device blocked"):
            require_cleanup([ValueError("device blocked")])
    def test_deadline_exit_race_still_latches(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            p=Mock(pid=123);p.poll.return_value=0
            with patch("scripts.x369_device_lease.local_lease",return_value=lease):
                terminate_bounded(p,(None,"cursor"),deadline_exceeded=True)
            p.kill.assert_not_called()
            with self.assertRaisesRegex(ValueError,"supervisor fault"):lease.check()
    def test_already_exited_child_is_not_signalled(self):
        p=Mock();p.poll.return_value=0
        terminate_bounded(p,(None,"cursor"))
        p.kill.assert_not_called();p.wait.assert_not_called()
    def test_monitor_join_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            monitor=ChildMonitor(123,sysroot=Path(tmp),procroot=Path(tmp))
            monitor.thread=Mock();monitor.thread.is_alive.return_value=True
            q=monitor.finish()
            monitor.thread.join.assert_called_once_with(timeout=1.0)
            self.assertFalse(q["observation_complete"])
            self.assertTrue(q["monitor_join_timeout"])

    def test_cold_start_refuses_same_boot_without_running_checker(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            evidence=Path(tmp)/"incident.json";evidence.write_text("{}")
            with lease.lock(check=False):
                lease.adopt_fault(evidence,"boot")
                with patch("scripts.x369_device_lease.subprocess.run") as run:
                    with self.assertRaisesRegex(ValueError,"cold start"):
                        lease.admit_cold_boot(Path(tmp),evidence,"boot")
                    run.assert_not_called()
            self.assertEqual(lease.read()["status"],"blocked")

    def test_operational_admission_requires_observer(self):
        with tempfile.TemporaryDirectory() as tmp:
            lease=Lease(Path(tmp),"device","boot")
            with lease.lock():
                lease.arm();pid=lease.row["pid"];lease.finish()
            with lease.lock(check=False):
                lease.observe_exit(pid,0,None,dict(complete=True,fault_lines=[],end_cursor="old"))
                lease.row.update(requires_passive_observer=True);lease.persist()
            with patch("scripts.x369_device_lease.local_lease",return_value=lease):
                with self.assertRaisesRegex(ValueError,"passive observer"):
                    begin_supervision()
                monitor=Mock()
                with patch("scripts.x369_device_lease.GATE_OBSERVER",monitor), \
                     patch("scripts.x369_device_lease.kernel_since",return_value=dict(complete=True,fault_lines=[],end_cursor="new")):
                    with begin_supervision():pass
                monitor.admit.assert_called_once_with(90)

    def test_same_boot_software_refusal_requalification_and_refusals(self):
        from scripts.x369_device_lease import NEW_BOOT_CHECKER_HEAD,NEW_BOOT_CHECKER_BLOB,write_atomic,sha
        def make_blocked(root,*,returncode=1,error_type="ValueError",fault_lines=None,boot_id="boot-1",pid=999999):
            archive=root/"new-boot-test";archive.mkdir()
            (archive/"kernel.jsonl").write_text("{}\n")
            rec=dict(schema="gfx803.new-boot-operational.v1",device="0000:01:00.0",boot_id="boot-1",
                journal_sha256=sha(archive/"kernel.jsonl"),operational_candidate=True,
                physical_retirement_certified=False,recovery_admitted=False,
                operator_residual_state_risk_accepted=True,power_removal_verified=False,
                hardware_generation=None,gpu_commands=0)
            write_atomic(archive/"receipt.json",rec)
            state=dict(schema="x369.device-lease.v1",status="blocked",device="0000:01:00.0",
                boot_id=boot_id,pid=pid,attempt_id="att-prior",reset_generation=None,
                requires_passive_observer=True,physical_retirement_certified=False,
                error_type=error_type,exit_returncode=returncode,finished_ns=10,exit_observed_ns=11,
                cold_boot_receipt=dict(path=str(archive/"receipt.json"),sha256=sha(archive/"receipt.json"),
                    checker_head=NEW_BOOT_CHECKER_HEAD,checker_blob=NEW_BOOT_CHECKER_BLOB),
                kernel_observation=dict(complete=True,cursor="c0",end_cursor="c1",rows=0,
                    fault_lines=fault_lines or [],observer_session_id="obs-1",
                    coredump_info=dict(returncode=1,stdout="",stderr="No coredumps found.\n")))
            write_atomic(root/"state.json",state)
            return Lease(root,"0000:01:00.0","boot-1")
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"ok";root.mkdir();proc=Path(tmp)/"proc";proc.mkdir()
            kfd=Path(tmp)/"kfd";kfd.mkdir();pci=Path(tmp)/"pci";(pci/"0000:01:00.0/drm").mkdir(parents=True)
            lease=make_blocked(root)
            prior_sha=sha(lease.state)
            with patch("scripts.x369_device_lease.kernel_full_boot",return_value=dict(complete=True,rows=42,end_cursor="c2")), \
                 patch("scripts.x369_device_lease.kernel_since",return_value=dict(complete=True,fault_lines=[],end_cursor="c2")):
                with self.assertRaisesRegex(ValueError,"missing-teardown"):
                    lease.requalify_software_refusal(accept_missing_teardown_risk=False,proc_root=proc,kfd_proc_root=kfd,pci_root=pci)
                row=lease.requalify_software_refusal(accept_missing_teardown_risk=True,proc_root=proc,kfd_proc_root=kfd,pci_root=pci)
            self.assertEqual(row["status"],"complete")
            self.assertEqual(row["stage"],"same_boot_software_refusal_requalified")
            self.assertTrue(row["historical_teardown_receipt_missing"])
            self.assertFalse(row["physical_retirement_certified"])
            self.assertFalse(row["real_recovery_admitted"])
            req=json.loads(Path(row["same_boot_requal_receipt"]["path"]).read_text())
            self.assertEqual(req["prior_state_sha256"],prior_sha)
            self.assertTrue(req["historical_teardown_receipt_missing"])
        for label,kw in [
            ("sigabrt",dict(returncode=-6,error_type="CalledProcessError")),
            ("kernel_fault",dict(fault_lines=[{"MESSAGE":"ring gfx timeout"}])),
            ("foreign_boot",dict(boot_id="boot-other")),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)/label;root.mkdir();proc=Path(tmp)/"proc";proc.mkdir()
                kfd=Path(tmp)/"kfd";kfd.mkdir();pci=Path(tmp)/"pci";(pci/"0000:01:00.0/drm").mkdir(parents=True)
                lease=make_blocked(root,**kw)
                with patch("scripts.x369_device_lease.kernel_full_boot",return_value=dict(complete=True,rows=42,end_cursor="c2")), \
                     patch("scripts.x369_device_lease.kernel_since",return_value=dict(complete=True,fault_lines=[],end_cursor="c2")):
                    with self.assertRaises(ValueError):
                        lease.requalify_software_refusal(accept_missing_teardown_risk=True,proc_root=proc,kfd_proc_root=kfd,pci_root=pci)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"kfd_busy";root.mkdir();proc=Path(tmp)/"proc";proc.mkdir()
            kfd=Path(tmp)/"kfd";kfd.mkdir();(kfd/"1234").mkdir()
            pci=Path(tmp)/"pci";(pci/"0000:01:00.0/drm").mkdir(parents=True)
            lease=make_blocked(root)
            with patch("scripts.x369_device_lease.kernel_full_boot",return_value=dict(complete=True,rows=42,end_cursor="c2")), \
                 patch("scripts.x369_device_lease.kernel_since",return_value=dict(complete=True,fault_lines=[],end_cursor="c2")):
                with self.assertRaisesRegex(ValueError,"active KFD"):
                    lease.requalify_software_refusal(accept_missing_teardown_risk=True,proc_root=proc,kfd_proc_root=kfd,pci_root=pci)

class PerformanceReturn(unittest.TestCase):
    def test_actual_receipt_reopen(self):
        from scripts.x369_device_lease import Lease,sha
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/"uninterrupted";out.mkdir();lease=Lease(root/"lease","device","boot")
            cp=root/"step8.pt";cp.write_bytes(b"original")
            def write(name,row):
                p=root/name;p.write_text(json.dumps(row));return sha(p)
            spec=write("uninterrupted.json",dict(source_head="source",teacher=dict(path=str(cp)),min_training_tok_s=900))
            plan=write("plan.json",dict(source_head="source",specs=dict(uninterrupted=spec)))
            n=write("uninterrupted.native.json",dict(pid=12,pgid=11,session="session",
                closed=True,fences_retired=True,hip_initialized=False,settled=dict(step=16),physical_retirement_certified=False))
            rows=[dict(step=t,target_tokens=4032,seconds=6.,baseline_route_guard=True,
                registered_source_objective_acceptance=True,backward_calls=0,native_model_calls=1) for t in range(9,17)]
            rr=dict(schema="x369.persistent-performance-refusal.v1",phase="uninterrupted",pid=11,native_pid=12,
                session="session",plan_sha256=plan,native_sha256=n,hip_synchronized=True,passed=False,
                checkpoint_written=False,start=8,end=16,floor=900,trace=rows,target_tokens=32256,
                seconds=48.,target_tok_s=672.,input_checkpoint_sha256=sha(cp),release_admitted=False)
            ret=dict(schema="x369.persistent-group-returned.v1",phase="uninterrupted",pid=11,native_pid=12,
                session="session",plan_sha256=plan,native_sha256=n,boot_id="boot",passed=False,
                checkpoint_sha256=None,disposition="performance_refused",release_admitted=False)
            old=dict(output=str(out),spec_sha256=spec,source_head="source",pid=11,boot_id="boot",
                performance_guard_receipt=dict(phase="uninterrupted",native_pid=12,session="session"))
            def publish(row):
                digest=write("uninterrupted.performance-refusal.json",row)
                old["performance_guard_receipt"]["artifact_sha256"]=digest
                write("uninterrupted.returned.json",dict(ret,artifact_sha256=digest))
            publish(rr)
            self.assertTrue(lease.verify_performance_return(old))
            for changes in (dict(target_tok_s=900.),dict(hip_synchronized=False),dict(checkpoint_written=True),
                    dict(trace=[dict(v,baseline_route_guard=False) for v in rows]),dict(input_checkpoint_sha256="wrong")):
                publish(dict(rr,**changes));self.assertFalse(lease.verify_performance_return(old))
            publish(rr);(out/"step_000016.pt").write_bytes(b"not allowed")
            self.assertFalse(lease.verify_performance_return(old))
            # The distinct stability profile extends exactly to 20, not arbitrary horizons.
            (out/"step_000016.pt").unlink()
            spec=write("uninterrupted.json",dict(source_head="source",teacher=dict(path=str(cp)),min_training_tok_s=900,
                steps=20,chunk_steps=12,queue_transition=dict(schema="x369.step8-stability-transition.v1")))
            plan=write("plan.json",dict(schema="x369.step8-stability-plan.v1",steps=[8,20],source_head="source",
                specs=dict(uninterrupted=spec)))
            n=write("uninterrupted.native.json",dict(pid=12,pgid=11,session="session",closed=True,fences_retired=True,
                hip_initialized=False,settled=dict(step=20),physical_retirement_certified=False))
            old["spec_sha256"]=spec
            ret.update(plan_sha256=plan,native_sha256=n)
            rows20=[dict(rows[0],step=t) for t in range(9,21)]
            rr20=dict(rr,plan_sha256=plan,native_sha256=n,trace=rows20,end=20,target_tokens=48384,seconds=72.)
            publish(rr20);self.assertTrue(lease.verify_performance_return(old))
            publish(dict(rr20,end=64));self.assertFalse(lease.verify_performance_return(old))
            publish(rr20);(out/"step_000020.pt").write_bytes(b"not allowed")
            self.assertFalse(lease.verify_performance_return(old))
            (out/"step_000020.pt").unlink()
            spec=write("uninterrupted.json",dict(source_head="source",teacher=dict(path=str(cp)),min_training_tok_s=900,
                steps=24,chunk_steps=16,queue_transition=dict(schema="x369.step8-stability16-transition.v1")))
            plan=write("plan.json",dict(schema="x369.step8-stability16-plan.v1",steps=[8,24],source_head="source",
                specs=dict(uninterrupted=spec)))
            n=write("uninterrupted.native.json",dict(pid=12,pgid=11,session="session",closed=True,fences_retired=True,
                hip_initialized=False,settled=dict(step=24),physical_retirement_certified=False))
            old["spec_sha256"]=spec;ret.update(plan_sha256=plan,native_sha256=n)
            rows24=[dict(rows[0],step=t) for t in range(9,25)]
            rr24=dict(rr,plan_sha256=plan,native_sha256=n,trace=rows24,end=24,target_tokens=64512,seconds=96.)
            publish(rr24);self.assertTrue(lease.verify_performance_return(old))
            publish(dict(rr24,end=20));self.assertFalse(lease.verify_performance_return(old))
            publish(rr24);(out/"step_000024.pt").write_bytes(b"not allowed")
            self.assertFalse(lease.verify_performance_return(old))
            (out/"step_000024.pt").unlink()
            spec=write("uninterrupted.json",dict(source_head="source",teacher=dict(path=str(cp)),min_training_tok_s=900,
                steps=96,chunk_steps=88,queue_transition=dict(schema="x369.step8-stability5m-transition.v1")))
            plan=write("plan.json",dict(schema="x369.step8-stability5m-plan.v1",steps=[8,96],source_head="source",
                specs=dict(uninterrupted=spec)))
            n=write("uninterrupted.native.json",dict(pid=12,pgid=11,session="session",closed=True,fences_retired=True,
                hip_initialized=False,settled=dict(step=96),physical_retirement_certified=False))
            old["spec_sha256"]=spec;ret.update(plan_sha256=plan,native_sha256=n)
            rows96=[dict(rows[0],step=t) for t in range(9,97)]
            rr96=dict(rr,plan_sha256=plan,native_sha256=n,trace=rows96,end=96,target_tokens=354816,seconds=528.)
            publish(rr96);self.assertTrue(lease.verify_performance_return(old))
            publish(dict(rr96,end=24));self.assertFalse(lease.verify_performance_return(old))
            publish(rr96);(out/"step_000096.pt").write_bytes(b"not allowed")
            self.assertFalse(lease.verify_performance_return(old))
    def test_group_receipt_and_fault_controls(self):
        from scripts.x369_device_lease import Lease
        for label,rc,group,fault,proof_ok in (
                ("clean",0,True,False,True),("bad_exit",1,True,False,True),
                ("descendant",0,False,False,True),("fault",0,True,True,True),
                ("bad_artifact",0,True,False,False)):
            with self.subTest(label=label),tempfile.TemporaryDirectory() as tmp:
                lease=Lease(Path(tmp),"device","boot")
                lease.arm();pid=lease.row["pid"]
                lease.row["requires_passive_observer"]=True
                lease.record_performance_refusal(dict(schema="x369.persistent-performance-refusal.v1",
                    phase="uninterrupted",pid=pid,native_pid=pid+1,session="session",passed=False,
                    checkpoint_written=False,hip_synchronized=True,target_tok_s=633.,floor=900),"hash")
                lease.finish()
                journal=dict(complete=True,fault_lines=["fault"] if fault else [],observer_session_id="obs",
                    process_group_observation=dict(pgid=pid,leader_reaped=True,group_absent=group,abnormal=not group))
                with patch.object(lease,"verify_performance_return",return_value=proof_ok):
                    if label=="clean":
                        lease.observe_exit(pid,rc,None,journal)
                        self.assertEqual(lease.read()["workload_disposition"],"performance_refused")
                        self.assertEqual(lease.read()["status"],"complete")
                    else:
                        with self.assertRaises(ValueError):lease.observe_exit(pid,rc,None,journal)
                        self.assertEqual(lease.read()["status"],"blocked")

if __name__=="__main__":unittest.main()
