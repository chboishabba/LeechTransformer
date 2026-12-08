"""CPU-only phase handoff and immutable bank seal regressions."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from models.x369_bank_snapshot import InitialBanks
from scripts.x369_source_acceptance import model_digest
from scripts.x369_runtime_phase_worker import identity,checked_predecessor,require_current_predecessor
from scripts.x369_queue_transition import failed_boot,sha
from tests.test_x369_geometric_p0 import fixture

class PhaseHandoff(unittest.TestCase):
    def test_historical_boots_refused(self):
        self.assertTrue(failed_boot("83ccf744-b114-4c42-8627-195dae4abf52"))
        self.assertTrue(failed_boot("2708a364-cab5-417b-9c46-b773599dddd1"))
    def test_native_bytes_import_and_tamper(self):
        m=fixture().eval();a=InitialBanks(m,model_digest(m))
        # Synthetic basis exercises transport only, not native correctness.
        basis=np.zeros(m.resonance_loss_fn.basis.numel(),np.float32).tobytes()
        raw=dict(a._raw,basis=basis)
        seal=dict(schema="x369.initial-bank-native-seal.v1",model_sha256=model_digest(m),
            native_basis_original=True,upload_exact=True,hip_synchronized_before_vulkan=True,
            bank_hashes={n:hashlib.sha256(v).hexdigest() for n,v in raw.items()},
            bank_bytes={n:len(v) for n,v in raw.items()})
        with self.assertRaises(ValueError):
            a.adopt_retired_hip_seal(m,seal,b"\x01"+basis[1:])
        a.adopt_retired_hip_seal(m,seal,basis)
        self.assertTrue(a._phase_imported)
        self.assertEqual(a.export_native_basis(),basis)
    def test_observed_predecessor_and_intervening_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"plan.json").write_text("{}")
            plan={"source_head":"a"*40};boot="new-boot"
            ident=identity(p,plan,"hip_before",boot)
            r={"identity":ident,"pid":11,"passed":True}
            st={"status":"complete","pid":11,"boot_id":boot,"source_head":plan["source_head"],
                "exit_returncode":0,"kernel_observation":{"complete":True,"fault_lines":[]},
                "physical_retirement_certified":False}
            def write(n,v):(p/n).write_text(json.dumps(v))
            write("hip_before.json",r);write("hip_before.lease.json",st)
            write("state.json",st)
            e={"identity":ident,"receipt_sha256":sha(p/"hip_before.json"),"pid":11,
                "status":"complete","returncode":0,"physical_retirement_certified":False,
                "lease_copy_sha256":sha(p/"hip_before.lease.json"),"lease_state_sha256":sha(p/"state.json")}
            write("hip_before.exit.json",e)
            self.assertEqual(checked_predecessor(p,plan,"hip_before",boot),r)
            lease=SimpleNamespace(state=p/"state.json")
            require_current_predecessor(p,"vulkan_forward",lease,{})
            write("state.json",dict(st,pid=12))
            with self.assertRaises(ValueError):require_current_predecessor(p,"vulkan_forward",lease,{})
            write("hip_before.lease.json",dict(st,status="blocked"))
            with self.assertRaises(ValueError):checked_predecessor(p,plan,"hip_before",boot)
