"""CPU-only persistent authority and real private exec transport controls."""
import json,os,socket,subprocess,sys,tempfile,unittest
from pathlib import Path
from multiprocessing.connection import Connection
from types import SimpleNamespace
from scripts.x369_persistent_transition import BOOT,PHASES,phase_scope,validate_live_predecessor
from scripts.x369_persistent_owner import session_id
from scripts.x369_queue_transition import sha,read

class PersistentTransition(unittest.TestCase):
    def test_phase_scope(self):
        root=Path("/tmp/test")
        self.assertEqual([phase_scope(root,p)[3] for p in PHASES],[8,8,8,8,12])
        self.assertEqual([phase_scope(root,p)[2] for p in PHASES],["spv_model","spv_local",None,None,None])
        with self.assertRaises(ValueError):phase_scope(root,"split20")

    def test_actual_predecessor_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);state=root/"state.json";checked=[];cross=root/"cross";cross.mkdir()
            base={"status":"complete","exit_returncode":0,"requires_passive_observer":True,
                "kernel_observation":{"complete":True,"fault_lines":[]}}
            def write(path,value):path.write_text(json.dumps(value))
            write(state,base);write(cross/"lease-copy.json",base)
            plan={"predecessor":{"boot_id":BOOT,"lease_state_sha256":sha(state),"cross":str(cross)}}
            write(root/"plan.json",plan)
            lease=SimpleNamespace(state=state,boot_id=BOOT,device="0000:01:00.0",read=lambda:read(state),_verify_boot_receipt=checked.append)
            self.assertEqual(validate_live_predecessor(lease,root,plan,"spv_model"),base)
            self.assertEqual(checked,[base])
            write(state,dict(base,attempt_id="intervening"))
            with self.assertRaises(ValueError):validate_live_predecessor(lease,root,plan,"spv_model")
            group=dict(pgid=11,group_absent=True,leader_reaped=True,abnormal=False)
            actual=dict(base,pid=11,kernel_observation=dict(base["kernel_observation"],process_group_observation=group))
            write(state,actual);write(root/"spv_model.lease.json",actual)
            returned=dict(schema="x369.persistent-group-returned.v1",phase="spv_model",
                plan_sha256=sha(root/"plan.json"),passed=True,pid=11,artifact_sha256="a",checkpoint_sha256=None)
            write(root/"spv_model.returned.json",returned)
            obs=dict(schema="x369.persistent-group-observed.v1",phase="spv_model",plan_sha256=sha(root/"plan.json"),
                passed=True,lease_state_sha256=sha(state),lease_copy_sha256=sha(root/"spv_model.lease.json"),
                returned_sha256=sha(root/"spv_model.returned.json"),artifact_sha256="a",checkpoint_sha256=None)
            write(root/"spv_model.observed.json",obs)
            self.assertEqual(validate_live_predecessor(lease,root,plan,"spv_local"),actual)
            for key,val in (("phase","spv_local"),("passed",False),("plan_sha256","wrong"),("returned_sha256","wrong")):
                write(root/"spv_model.observed.json",dict(obs,**{key:val}))
                with self.assertRaises(ValueError):validate_live_predecessor(lease,root,plan,"spv_local")
            write(root/"spv_model.observed.json",obs);write(root/"spv_model.lease.json",dict(actual,status="blocked"))
            with self.assertRaises(ValueError):validate_live_predecessor(lease,root,plan,"spv_local")

    def test_new_boot_admission_not_historical_score_authority(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);state=root/"state.json";checked=[]
            base=dict(status="complete",stage="cold_boot_operational_candidate",pid=None,
                real_recovery_admitted=False,requires_passive_observer=True,
                kernel_observation=dict(complete=True,fault_lines=[]))
            state.write_text(json.dumps(base))
            plan=dict(predecessor=dict(boot_id=BOOT,operational=dict(boot_id="fresh",state=base,lease_state_sha256=sha(state))))
            lease=SimpleNamespace(state=state,boot_id="fresh",device="0000:01:00.0",
                read=lambda:read(state),_verify_boot_receipt=checked.append)
            self.assertEqual(validate_live_predecessor(lease,root,plan,"spv_model"),base)
            self.assertEqual(checked,[base])
            lease.boot_id=BOOT
            with self.assertRaises(ValueError):validate_live_predecessor(lease,root,plan,"spv_model")
            lease.boot_id="fresh"
            state.write_text(json.dumps(dict(base,status="blocked")))
            with self.assertRaises(ValueError):validate_live_predecessor(lease,root,plan,"spv_model")

    def test_fixed_stability_scope(self):
        from scripts.x369_persistent_transition import phase_order,phase_end,STABILITY_SCHEMA
        plan=dict(schema=STABILITY_SCHEMA,steps=[8,20],specs={"uninterrupted":"digest"})
        self.assertEqual(phase_order(plan),PHASES[:3]);self.assertEqual(phase_end(plan,"uninterrupted"),20)
        with self.assertRaises(ValueError):phase_end(plan,"split12")
        with self.assertRaises(ValueError):phase_order(dict(plan,steps=[8,64]))
        self.assertEqual(phase_order({}),PHASES)

    def test_stability_prior_exact_binding(self):
        from scripts.x369_persistent_transition import observed_stability_prior,STABILITY_PRIOR_HEAD
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);state=root/"state.json"
            def write(path,obj):path.write_text(json.dumps(obj))
            plan=dict(source_head=STABILITY_PRIOR_HEAD,schema="x369.step8-persistent-plan.v1",
                predecessor=dict(operational=dict(boot_id="fresh")))
            write(root/"plan.json",plan)
            base=dict(status="complete",exit_returncode=0,workload_disposition="performance_refused",
                source_head=STABILITY_PRIOR_HEAD,output=str(root/"uninterrupted"),device="0000:01:00.0",
                boot_id="fresh",requires_passive_observer=True,physical_retirement_certified=False,pid=11,
                performance_guard_receipt=dict(artifact_sha256="artifact"),
                kernel_observation=dict(complete=True,fault_lines=[],process_group_observation=
                    dict(pgid=11,leader_reaped=True,group_absent=True,abnormal=False)))
            write(state,base);write(root/"uninterrupted.lease.json",base)
            write(root/"uninterrupted.returned.json",{})
            q=dict(schema="x369.persistent-group-observed.v1",phase="uninterrupted",passed=False,
                checkpoint_sha256=None,plan_sha256=sha(root/"plan.json"),lease_copy_sha256=sha(root/"uninterrupted.lease.json"),
                lease_state_sha256=sha(state),artifact_sha256="artifact",returned_sha256=sha(root/"uninterrupted.returned.json"))
            write(root/"uninterrupted.observed.json",q)
            lease=SimpleNamespace(state=state,boot_id="fresh",device="0000:01:00.0",
                check_current_cold_boot=lambda:read(state),verify_performance_return=lambda s:True)
            with patch("scripts.x369_persistent_transition.STABILITY_PRIOR_PLAN",sha(root/"plan.json")):
                self.assertEqual(observed_stability_prior(lease,root)["state"],base)
                write(state,dict(base,status="blocked"))
                with self.assertRaises(ValueError):observed_stability_prior(lease,root)
                write(state,base);lease.verify_performance_return=lambda s:False
                with self.assertRaises(ValueError):observed_stability_prior(lease,root)
                lease.verify_performance_return=lambda s:True
                write(root/"uninterrupted.observed.json",dict(q,lease_state_sha256="wrong"))
                with self.assertRaises(ValueError):observed_stability_prior(lease,root)

    def test_fixed_sixteen_scope(self):
        from scripts.x369_persistent_transition import phase_order,phase_end,STABILITY16_SCHEMA
        plan=dict(schema=STABILITY16_SCHEMA,steps=[8,24],specs={"uninterrupted":"digest"})
        self.assertEqual(phase_order(plan),PHASES[:3]);self.assertEqual(phase_end(plan,"uninterrupted"),24)
        with self.assertRaises(ValueError):phase_end(plan,"split12")
        with self.assertRaises(ValueError):phase_order(dict(plan,steps=[8,20]))
        with self.assertRaises(ValueError):phase_order(dict(plan,steps=[8,64]))

    def test_sixteen_prior_and_timing_budget(self):
        from scripts.x369_persistent_transition import observed_stability_prior,STABILITY16_PRIOR_HEAD,STABILITY_SCHEMA
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);state=root/"state.json"
            def write(path,obj):path.write_text(json.dumps(obj))
            plan=dict(source_head=STABILITY16_PRIOR_HEAD,schema=STABILITY_SCHEMA,predecessor=dict(operational=dict(boot_id="fresh")))
            write(root/"plan.json",plan)
            pin=sha(root/"plan.json")
            base=dict(status="complete",exit_returncode=0,workload_disposition="performance_refused",
                source_head=STABILITY16_PRIOR_HEAD,output=str(root/"uninterrupted"),device="0000:01:00.0",
                boot_id="fresh",requires_passive_observer=True,physical_retirement_certified=False,pid=11,
                performance_guard_receipt=dict(artifact_sha256="artifact"),
                kernel_observation=dict(complete=True,fault_lines=[],process_group_observation=
                    dict(pgid=11,leader_reaped=True,group_absent=True,abnormal=False)),
                realtime_ns=1000000000,exit_observed_ns=65833000000)
            write(root/"uninterrupted.returned.json",{})
            write(root/"uninterrupted.performance-refusal.json",dict(start=8,end=20,target_tokens=48384,
                seconds=58.385,trace=[dict(resident_setup_seconds=13.291,resident_close_seconds=3.326)]))
            result=dict(schema="x369.step8-stability-result.v1",plan_sha256=pin,source_head=STABILITY16_PRIOR_HEAD,
                boot_id="fresh",stability_execution_passed=True,performance_passed=False,updates=12,memory_samples_complete=True)
            def publish(row):
                write(state,row);write(root/"uninterrupted.lease.json",row)
                q=dict(schema="x369.persistent-group-observed.v1",phase="uninterrupted",passed=False,
                    checkpoint_sha256=None,plan_sha256=pin,lease_copy_sha256=sha(root/"uninterrupted.lease.json"),
                    lease_state_sha256=sha(state),artifact_sha256="artifact",returned_sha256=sha(root/"uninterrupted.returned.json"))
                write(root/"uninterrupted.observed.json",q)
                write(root/"result.json",dict(result,groups={"uninterrupted":sha(root/"uninterrupted.observed.json")}))
            lease=SimpleNamespace(state=state,boot_id="fresh",device="0000:01:00.0",
                check_current_cold_boot=lambda:read(state),verify_performance_return=lambda s:True)
            with patch("scripts.x369_persistent_transition.STABILITY16_PRIOR_PLAN",pin):
                publish(base)
                timing=observed_stability_prior(lease,root,updates=16)["timing_projection"]
                self.assertAlmostEqual(timing["modeled_arm_to_observed_exit_seconds"],78.7556666667)
                publish(dict(base,exit_observed_ns=71000000000))
                with self.assertRaisesRegex(ValueError,"margin"):observed_stability_prior(lease,root,updates=16)
                publish(base);write(root/"result.json",dict(read(root/"result.json"),memory_samples_complete=False))
                with self.assertRaises(ValueError):observed_stability_prior(lease,root,updates=16)

    def test_five_minute_prior_and_timing_budget(self):
        from scripts.x369_persistent_transition import observed_stability_prior,STABILITY5M_PRIOR_HEAD,STABILITY16_SCHEMA
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);state=root/"state.json"
            def write(path,obj):path.write_text(json.dumps(obj))
            plan=dict(source_head=STABILITY5M_PRIOR_HEAD,schema=STABILITY16_SCHEMA,predecessor=dict(operational=dict(boot_id="fresh")))
            write(root/"plan.json",plan)
            pin=sha(root/"plan.json")
            base=dict(status="complete",exit_returncode=0,workload_disposition="performance_refused",
                source_head=STABILITY5M_PRIOR_HEAD,output=str(root/"uninterrupted"),device="0000:01:00.0",
                boot_id="fresh",requires_passive_observer=True,physical_retirement_certified=False,pid=11,
                performance_guard_receipt=dict(artifact_sha256="artifact"),
                kernel_observation=dict(complete=True,fault_lines=[],process_group_observation=
                    dict(pgid=11,leader_reaped=True,group_absent=True,abnormal=False)),
                realtime_ns=1000000000,exit_observed_ns=79246000000)
            write(root/"uninterrupted.returned.json",{})
            write(root/"uninterrupted.performance-refusal.json",dict(start=8,end=24,target_tokens=64512,
                seconds=72.097,trace=[dict(resident_setup_seconds=13.898,resident_close_seconds=1.923)]))
            result=dict(schema="x369.step8-stability-result.v1",plan_sha256=pin,source_head=STABILITY5M_PRIOR_HEAD,
                boot_id="fresh",stability_execution_passed=True,performance_passed=False,updates=16,memory_samples_complete=True)
            def publish(row):
                write(state,row);write(root/"uninterrupted.lease.json",row)
                q=dict(schema="x369.persistent-group-observed.v1",phase="uninterrupted",passed=False,
                    checkpoint_sha256=None,plan_sha256=pin,lease_copy_sha256=sha(root/"uninterrupted.lease.json"),
                    lease_state_sha256=sha(state),artifact_sha256="artifact",returned_sha256=sha(root/"uninterrupted.returned.json"))
                write(root/"uninterrupted.observed.json",q)
                write(root/"uninterrupted.lifetime.json",dict(phase="uninterrupted",plan_sha256=pin,
                    observed_sha256=sha(root/"uninterrupted.observed.json"),child_wait_limit_seconds=90,
                    supervisor_call_seconds=82.0))
                write(root/"result.json",dict(result,groups={"uninterrupted":sha(root/"uninterrupted.observed.json")},
                    lifetime_receipts={"uninterrupted":sha(root/"uninterrupted.lifetime.json")}))
            lease=SimpleNamespace(state=state,boot_id="fresh",device="0000:01:00.0",
                check_current_cold_boot=lambda:read(state),verify_performance_return=lambda s:True)
            with patch("scripts.x369_persistent_transition.STABILITY5M_PRIOR_PLAN",pin):
                publish(base)
                timing=observed_stability_prior(lease,root,updates=88)["timing_projection"]
                self.assertAlmostEqual(timing["modeled_active_seconds"],309.518)
                self.assertAlmostEqual(timing["modeled_supervisor_call_seconds"],335.242)
                life=read(root/"uninterrupted.lifetime.json")
                write(root/"uninterrupted.lifetime.json",dict(life,supervisor_call_seconds=200))
                with self.assertRaises(ValueError):observed_stability_prior(lease,root,updates=88)
                publish(base);write(root/"result.json",dict(read(root/"result.json"),memory_samples_complete=False))
                with self.assertRaises(ValueError):observed_stability_prior(lease,root,updates=88)

    def test_fixed_five_minute_scope(self):
        from scripts.x369_persistent_transition import phase_order,phase_end,STABILITY5M_SCHEMA
        plan=dict(schema=STABILITY5M_SCHEMA,steps=[8,96],specs={"uninterrupted":"digest"})
        self.assertEqual(phase_order(plan),PHASES[:3]);self.assertEqual(phase_end(plan,"uninterrupted"),96)
        with self.assertRaises(ValueError):phase_end(plan,"split12")
        with self.assertRaises(ValueError):phase_order(dict(plan,steps=[8,24]))
        with self.assertRaises(ValueError):phase_order(dict(plan,steps=[8,64]))

    def test_diagnostic_cold_boot_binds_archived_failure_and_latch(self):
        from scripts.x369_persistent_transition import (diagnostic_cold_boot,FAILED5M_HEAD,
            FAILED5M_BOOT,STABILITY5M_SCHEMA)
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prior=root/"failed";prior.mkdir();archive=root/"archive";archive.mkdir()
            def write(path,row):path.write_text(json.dumps(row))
            write(prior/"plan.json",dict(source_head=FAILED5M_HEAD,schema=STABILITY5M_SCHEMA,steps=[8,96]))
            pin=sha(prior/"plan.json")
            write(prior/"run-start.json",dict(plan_sha256=pin,boot_id=FAILED5M_BOOT))
            old=dict(status="blocked",boot_id=FAILED5M_BOOT,pid=519248,source_head=FAILED5M_HEAD,
                output=str(prior/"uninterrupted"),error_type="ValueError",exit_returncode=1,
                kernel_observation=dict(complete=True,fault_lines=[],process_group_observation=dict(group_absent=True)))
            write(archive/"fault-0.json",old);blocked=sha(archive/"fault-0.json")
            write(archive/"fault-1.json",dict(schema="x369.supervisor-fault.v1",boot_id=FAILED5M_BOOT,pid=519248,pgid=519248))
            rec=dict(operator_cold_power_cycle_confirmed=True,physical_retirement_certified=False,
                fault_sha256=[blocked,sha(archive/"fault-1.json")])
            state=dict(stage="cold_boot_operational_candidate",pid=None,real_recovery_admitted=False,
                cold_boot_receipt=dict(path=str(archive/"receipt.json")))
            write(root/"state.json",state)
            lease=SimpleNamespace(boot_id="fresh",device="0000:01:00.0",state=root/"state.json",
                check_current_cold_boot=lambda:read(root/"state.json"),_verify_boot_receipt=lambda s:rec)
            with patch("scripts.x369_persistent_transition.FAILED5M_PLAN",pin),patch(
                    "scripts.x369_persistent_transition.FAILED5M_LEASE",blocked):
                out=diagnostic_cold_boot(lease,prior)
                self.assertEqual(out["archived_latch_sha256"],rec["fault_sha256"][1:])
                self.assertFalse(out["physical_retirement_certified"])
                lease.boot_id=FAILED5M_BOOT
                with self.assertRaises(ValueError):diagnostic_cold_boot(lease,prior)
                lease.boot_id="fresh"
                rec["fault_sha256"]=[blocked]
                with self.assertRaises(ValueError):diagnostic_cold_boot(lease,prior)
                rec["fault_sha256"].append(sha(archive/"fault-1.json"))
                write(archive/"fault-1.json",{"tampered":True})
                with self.assertRaises(ValueError):diagnostic_cold_boot(lease,prior)
                write(prior/"result.json",{})
                with self.assertRaises(ValueError):diagnostic_cold_boot(lease,prior)

    def test_session_binding(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/"plan.json").write_text("{}");base=session_id(p,"spv_model","attempt","model")
            self.assertEqual(len(base),64)
            for args in (("spv_local","attempt","model"),("spv_model","other","model"),("spv_model","attempt","other")):
                self.assertNotEqual(base,session_id(p,*args))
            (p/"plan.json").write_text('{"changed":true}')
            self.assertNotEqual(base,session_id(p,"spv_model","attempt","model"))

    def test_real_private_exec_ipc(self):
        with tempfile.TemporaryDirectory() as td:
            fd=os.open(Path(td)/"guard",os.O_RDWR|os.O_CREAT,0o600)
            a,b=socket.socketpair()
            try:
                program="import os,sys; from multiprocessing.connection import Connection; fd=int(sys.argv[1]); g=int(sys.argv[2]); os.fstat(g); c=Connection(fd); q=c.recv(); c.send(dict(q=q,pid=os.getpid(),pgid=os.getpgrp(),inode=os.fstat(g).st_ino)); c.close()"
                child=subprocess.Popen([sys.executable,"-c",program,str(b.fileno()),str(fd)],pass_fds=(fd,b.fileno()))
                conn=Connection(a.detach());b.close()
                with conn:
                    q={"revision":b"\x00\x00\x00\x80","seq":1};conn.send(q)
                    self.assertTrue(conn.poll(5));r=conn.recv()
                    self.assertEqual(r["q"],q);self.assertEqual(r["pid"],child.pid)
                    self.assertEqual(r["pgid"],os.getpgrp());self.assertEqual(r["inode"],os.fstat(fd).st_ino)
                self.assertEqual(child.wait(timeout=5),0)
            finally:a.close();b.close();os.close(fd)


class DurationProfilePolicy(unittest.TestCase):
    def test_registered_duration_scopes(self):
        from scripts.x369_queue_transition import stability_profile
        from scripts.x369_persistent_transition import phase_order,phase_end
        for n,end,wait in ((88,96,420),(176,184,780),(528,536,2100)):
            p=stability_profile(n)
            self.assertEqual((p["end"],p["wait"]),(end,wait))
            self.assertGreater(p["observer"],wait+180)
            plan=dict(schema=p["plan"],steps=[8,end],specs={"uninterrupted":"sha"})
            self.assertEqual(phase_order(plan),PHASES[:3])
            self.assertEqual(phase_end(plan,"uninterrupted"),end)
            with self.assertRaises(ValueError):phase_order(dict(plan,steps=[8,end+1]))
        for n in (0,89,175,529,176.0,"176"):
            with self.assertRaises(ValueError):stability_profile(n)


class LatestReplay63Binding(unittest.TestCase):
    def test_exact_latest_archive_and_witness(self):
        from scripts.x369_persistent_transition import (diagnostic_cold_boot,REPLAY63_HEAD,
            REPLAY63_BOOT,REPLAY63_PID,STABILITY5M_SCHEMA)
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);prior=root/"failed";prior.mkdir();archive=root/"archive";archive.mkdir()
            def write(path,row):path.write_text(json.dumps(row))
            write(prior/"plan.json",dict(source_head=REPLAY63_HEAD,schema=STABILITY5M_SCHEMA,steps=[8,96]))
            pin=sha(prior/"plan.json")
            write(prior/"run-start.json",dict(plan_sha256=pin,boot_id=REPLAY63_BOOT,local_capture=str(root)))
            witness=root/"uninterrupted.failed-baseline-host.pt";witness.write_bytes(b"fixture")
            old=dict(schema="x369.device-lease.v1",status="blocked",boot_id=REPLAY63_BOOT,
                pid=REPLAY63_PID,source_head=REPLAY63_HEAD,device="0000:01:00.0",
                output=str(prior/"uninterrupted"),error_type="ValueError",exit_returncode=1,
                kernel_observation=dict(complete=True,fault_lines=[],process_group_observation=
                    dict(pgid=REPLAY63_PID,leader_reaped=True,group_absent=True)))
            write(archive/"fault-0.json",old)
            write(archive/"fault-1.json",dict(schema="x369.supervisor-fault.v1",boot_id=REPLAY63_BOOT,
                pid=REPLAY63_PID,pgid=REPLAY63_PID))
            rec=dict(operator_cold_power_cycle_confirmed=True,physical_retirement_certified=False,
                fault_sha256=[sha(archive/"fault-0.json"),sha(archive/"fault-1.json")])
            state=dict(stage="cold_boot_operational_candidate",pid=None,real_recovery_admitted=False,
                cold_boot_receipt=dict(path=str(archive/"receipt.json")))
            write(root/"state.json",state)
            lease=SimpleNamespace(boot_id="fresh",device="0000:01:00.0",state=root/"state.json",
                check_current_cold_boot=lambda:read(root/"state.json"),_verify_boot_receipt=lambda s:rec)
            with patch("scripts.x369_persistent_transition.REPLAY63_PLAN",pin),patch(
                    "scripts.x369_persistent_transition.REPLAY63_WITNESS",sha(witness)):
                self.assertEqual(diagnostic_cold_boot(lease,prior)["failed_lease_sha256"],rec["fault_sha256"][0])
                lease.boot_id=REPLAY63_BOOT
                with self.assertRaises(ValueError):diagnostic_cold_boot(lease,prior)
                lease.boot_id="fresh"
                witness.write_bytes(b"changed")
                with self.assertRaises(ValueError):diagnostic_cold_boot(lease,prior)
                witness.write_bytes(b"fixture")
                rec["fault_sha256"].pop()
                with self.assertRaises(ValueError):diagnostic_cold_boot(lease,prior)


class SequentialDurationPolicy(unittest.TestCase):
    def fixture(self,root,updates,sequential=False):
        from scripts.x369_queue_transition import stability_profile
        profile=stability_profile(updates,sequential=sequential)
        run=root/"uninterrupted";run.mkdir(parents=True)
        start,end=profile["start"],profile["end"]
        head="a"*40;model="b"*64
        def write(path,value):path.write_text(json.dumps(value))
        spec=dict(source_head=head,steps=end,chunk_steps=updates,batch=64,min_training_tok_s=900,
            spv_forward=dict(tile_tokens=16,port_mode="parallel2"),
            queue_transition=dict(schema=profile["transition"],variant="uninterrupted",
                original_spec="/original/spec.json",original_spec_sha256="c"*64))
        write(root/"uninterrupted.json",spec)
        plan=dict(schema=profile["plan"],steps=[start,end],source_head=head,
            specs={"uninterrupted":sha(root/"uninterrupted.json")})
        write(root/"plan.json",plan);pin=sha(root/"plan.json")
        reg=run/"registration.json";write(reg,dict(spec=spec,source=dict(head=head),
            method="adaptive_unified",objective="ar",geometry="c2_c3_residual"))
        cp=run/f"step_{end:06d}.pt";cp.write_bytes(b"fixture checkpoint")
        rp=run/f"receipt_{end:06d}.json"
        trace=[dict(step=i,baseline_route_guard=True,registered_source_objective_acceptance=True,
            native_model_calls=1,backward_calls=0,target_tokens=4032,seconds=4.0,
            accepted=True,parameter_delta_norm=0.125) for i in range(1,end+1)]
        write(rp,dict(registration_sha256=sha(reg),step=end,start_step=start,trace=trace,
            checkpoint_sha256=sha(cp),model_sha256=model))
        state=dict(pid=41,source_head=head,output=str(run),status="complete",exit_returncode=0,
            boot_id="boot",device="0000:01:00.0",requires_passive_observer=True,physical_retirement_certified=False,
            kernel_observation=dict(complete=True,fault_lines=[],observer_session_id="obs",
                process_group_observation=dict(pgid=41,leader_reaped=True,group_absent=True,abnormal=False)))
        write(root/"uninterrupted.lease.json",state)
        native=root/"uninterrupted.native.json"
        write(native,dict(model_sha256=model,closed=True,fences_retired=True,hip_initialized=False,
            settled=dict(step=end),pgid=41))
        ret=root/"uninterrupted.returned.json"
        write(ret,dict(schema="x369.persistent-group-returned.v1",passed=True,phase="uninterrupted",
            plan_sha256=pin,artifact_sha256=sha(rp),checkpoint_sha256=sha(cp),native_sha256=sha(native),pid=41,boot_id="boot"))
        obs=root/"uninterrupted.observed.json"
        write(obs,dict(schema="x369.persistent-group-observed.v1",passed=True,phase="uninterrupted",
            plan_sha256=pin,artifact_sha256=sha(rp),checkpoint_sha256=sha(cp),
            lease_copy_sha256=sha(root/"uninterrupted.lease.json"),returned_sha256=sha(ret)))
        life=root/"uninterrupted.lifetime.json"
        write(life,dict(plan_sha256=pin,observed_sha256=sha(obs)))
        write(root/"result.json",dict(schema="x369.step8-stability-result.v1",plan_sha256=pin,
            source_head=head,boot_id="boot",passed=True,stability_execution_passed=True,performance_passed=True,
            memory_samples_complete=True,updates=updates,charged_tok_s=1008.0,target_tokens=4032*updates,
            charged_seconds=4.0*updates,checkpoint_sha256=sha(cp),groups={"uninterrupted":sha(obs)},
            lifetime_receipts={"uninterrupted":sha(life)}))
        return profile,head,spec,cp

    def test_sequential_profile_scopes(self):
        from scripts.x369_queue_transition import stability_profile
        from scripts.x369_persistent_transition import phase_order,phase_end,phase_scope
        for updates,start,end in ((176,96,272),(528,272,800)):
            p=stability_profile(updates,sequential=True)
            self.assertEqual((p["start"],p["end"]),(start,end))
            self.assertEqual(stability_profile(updates)["start"],8)
            with tempfile.TemporaryDirectory() as td:
                root=Path(td);plan=dict(schema=p["plan"],steps=[start,end],specs={"uninterrupted":"sha"})
                (root/"plan.json").write_text(json.dumps(plan))
                self.assertEqual(phase_order(plan),PHASES[:3])
                self.assertEqual(phase_end(plan,"uninterrupted"),end)
                self.assertEqual([phase_scope(root,x)[3] for x in PHASES[:3]],[start]*3)
                with self.assertRaises(ValueError):phase_order(dict(plan,steps=[8,end]))
        with self.assertRaises(ValueError):stability_profile(88,sequential=True)

    def test_reopen_exact_parent_and_construct_successor(self):
        from scripts.x369_queue_transition import stability_profile,construct_sequential_spec,validate_sequential_transition
        from scripts.x369_persistent_transition import historical_sequential_parent
        from unittest.mock import patch
        for previous,successor in ((88,176),(176,528)):
            with tempfile.TemporaryDirectory() as td:
                root=Path(td);p,head,old,cp=self.fixture(root,previous,sequential=previous==176)
                profile=stability_profile(successor,sequential=True)
                h=historical_sequential_parent(root,profile,head)
                self.assertEqual(h["checkpoint_sha256"],sha(cp))
                new=construct_sequential_spec(old,head,cp.parent,h["link"],profile)
                self.assertEqual(new["steps"],profile["end"])
                self.assertEqual(new["chunk_steps"],successor)
                self.assertEqual(new["continuation"]["step"],p["end"])
                with patch("scripts.x369_queue_transition.validate_transition",return_value=dict(implementation_head="impl",execution_core="core")):
                    authority=validate_sequential_transition(new,dict(head=head),root,profile)
                    self.assertEqual(authority["checkpoint_sha256"],sha(cp))
                    with self.assertRaises(ValueError):validate_sequential_transition(dict(new,min_training_tok_s=1),dict(head=head),root,profile)
                with self.assertRaises(ValueError):historical_sequential_parent(root,profile,"other")
                for path in (cp,root/"result.json",root/"uninterrupted.native.json",root/"uninterrupted.observed.json",root/"uninterrupted.lease.json"):
                    raw=path.read_bytes()
                    if path==cp:path.write_bytes(b"changed")
                    else:
                        obj=json.loads(raw)
                        if path.name=="result.json":obj["charged_tok_s"]=899.0
                        else:obj["unexpected"]=True
                        path.write_text(json.dumps(obj))
                    with self.assertRaises(ValueError):historical_sequential_parent(root,profile,head)
                    path.write_bytes(raw)
                self.assertEqual(historical_sequential_parent(root,profile,head),h)

    def test_independent_replay_not_sequential_parent(self):
        from scripts.x369_queue_transition import stability_profile
        from scripts.x369_persistent_transition import historical_sequential_parent
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);_,head,_,_=self.fixture(root,176,sequential=False)
            with self.assertRaises((ValueError,FileNotFoundError)):
                historical_sequential_parent(root,stability_profile(528,sequential=True),head)
