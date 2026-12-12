"""CPU regressions for startup ownership, not ROCr/GPU qualification."""
import json,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from models.model import LeechGPT,LeechConfig
from scripts.x369_startup import (prepare_c3,observe,equal,original_c2_view,
    native_probe,copy_plan,upload_complete,host_admission)
from scripts.x369_source_acceptance import model_digest
from scripts.x369_device_lease import Lease,sha,write_atomic

class Startup(unittest.TestCase):
    def test_original_model_and_reversible_route_view(self):
        cfg=LeechConfig(vocab_size=16,d_model=24,n_layers=2,n_heads=1,block_size=8,
            dropout=0.,lambda_geo=.01,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_guarded_ffn=True,moe_deployed_parity=True,moe_route_geometry="c2_invariant")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41);donor=LeechGPT(cfg).eval()
        probe=torch.tensor([[1,2,3]])
        m,w=prepare_c3(donor,"c2_c3_residual",probe)
        self.assertTrue(w["cpu_exact_probe"]);self.assertNotIn("native_exact_probe",w)
        h=model_digest(m);before=observe(donor,probe)
        with original_c2_view(m):self.assertTrue(equal(before,observe(m,probe)))
        self.assertEqual(m.cfg.moe_route_geometry,"c2_c3_residual")
        self.assertEqual(h,model_digest(m))
        with self.assertRaisesRegex(ValueError,"native probe"):
            native_probe(m,probe,zero_verified_on_cpu=True)
        upload_complete(m,"cpu") # CPU-only full-storage copy fixture.
        self.assertEqual(h,model_digest(m));self.assertTrue(equal(before,observe(m,probe)))

    def test_dense_alias_and_fill_restore(self):
        m=nn.Module();p=nn.Parameter(torch.arange(12.).reshape(3,4))
        m.register_parameter("p",p);m.register_parameter("alias",p)
        q=torch.arange(9.).reshape(3,3).T
        m.register_buffer("q",q);m.register_buffer("q_alias",q)
        stride=q.stride();before=q.clone()
        prior=torch.utils.deterministic.fill_uninitialized_memory
        torch.utils.deterministic.fill_uninitialized_memory=True
        try:
            calls=[]
            upload_complete(m,"cpu",before=lambda:calls.append("before"),after=lambda:calls.append("after"))
            self.assertEqual(calls,["before","after"])
            self.assertIs(m.p,m.alias);self.assertIs(m.q,m.q_alias)
            self.assertEqual(m.q.stride(),stride);self.assertTrue(torch.equal(m.q,before))
            self.assertTrue(torch.utils.deterministic.fill_uninitialized_memory)
            original=torch.Tensor.to
            def fail(*args,**kwargs):
                self.assertFalse(torch.utils.deterministic.fill_uninitialized_memory)
                raise RuntimeError("simulated copy error")
            with patch.object(torch.Tensor,"to",fail):
                with self.assertRaisesRegex(RuntimeError,"copy error"):upload_complete(m,"cpu")
            self.assertTrue(torch.utils.deterministic.fill_uninitialized_memory)
        finally:torch.utils.deterministic.fill_uninitialized_memory=prior
        m.register_buffer("hole",torch.arange(12.)[::2])
        with self.assertRaisesRegex(ValueError,"dense CPU storage"):copy_plan(m)

    def test_host_budget_and_persistent_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cp=root/"cp.zip"
            with zipfile.ZipFile(cp,"w") as z:z.writestr("data/0",b"123")
            (root/"meminfo").write_text("MemAvailable: 2000000 kB\nMemTotal: 4000000 kB\nSwapFree: 1000 kB\nSwapTotal: 1000 kB\n")
            self.assertTrue(host_admission(cp,proc=root)["estimate_only"])
            with self.assertRaisesRegex(ValueError,"host memory admission"):
                host_admission(cp,proc=root,extra_bytes=2**31)
            l=Lease(root/"lease","device","boot-a")
            with l.lock():
                l.arm(source_head="a");l.stage("upload.begin");l.stage("upload.end")
                with self.assertRaises(BlockingIOError):
                    with Lease(l.root,"device","boot-a").lock():pass
                # Simulate disappearance without finish: active persists.
            l2=Lease(l.root,"device","boot-b")
            with self.assertRaisesRegex(ValueError,"independent recovery"):
                with l2.lock():pass
            e=root/"evidence";e.write_text("fixture external evidence")
            receipt=root/"recovery.json"
            q=dict(schema="x369.external-recovery.v1",device="device",boot_id="boot-b",
                fault_state_sha256=sha(l.state),evidence_sha256=sha(e),passed=True)
            write_atomic(receipt,q)
            with l2.lock(check=False):
                with self.assertRaisesRegex(ValueError,"authority unavailable"):l2.recover(receipt,e)
            self.assertEqual(l2.read()["status"],"active")

    def test_parent_exit_is_not_physical_retirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            l=Lease(Path(tmp),"device","boot")
            with l.lock():
                l.arm();pid=l.row["pid"];l.finish()
            self.assertEqual(l.read()["status"],"workload_returned")
            with self.assertRaises(ValueError):
                with l.lock():pass
            with l.lock(check=False):
                l.observe_exit(pid,0,None,dict(complete=True,fault_lines=[]))
            self.assertFalse(l.read()["physical_retirement_certified"])
            self.assertIsNone(l.read()["reset_generation"])
            with l.lock():pass

    def test_exit_fault_or_missing_journal_blocks(self):
        for rc,journal in ((0,dict(complete=True,fault_lines=["QCM timeout"])),
                           (0,dict(complete=False)),(-6,dict(complete=True,fault_lines=[]))):
            with tempfile.TemporaryDirectory() as tmp:
                l=Lease(Path(tmp),"device","boot")
                with l.lock():
                    l.arm();pid=l.row["pid"];l.finish()
                with l.lock(check=False):
                    with self.assertRaises(ValueError):l.observe_exit(pid,rc,None,journal)
                self.assertEqual(l.read()["status"],"blocked")


if __name__=="__main__":unittest.main()
