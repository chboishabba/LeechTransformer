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
