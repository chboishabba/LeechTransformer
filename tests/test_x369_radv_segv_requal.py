import hashlib, json, tempfile, unittest
from pathlib import Path
from unittest import mock

from scripts import x369_device_lease as lease_mod


class RadvSegvRequalTests(unittest.TestCase):
    def _setup_lease(self, tmp: Path, *, stage="resident_x369_build", rc=-11, fault_lines=()):
        root = tmp / "lease"
        boot_dir = root / "new-boot-test"
        boot_dir.mkdir(parents=True)
        kernel_log = boot_dir / "kernel.jsonl"
        kernel_log.write_text("")
        ksha = hashlib.sha256(b"").hexdigest()
        receipt = {
            "schema": "gfx803.new-boot-operational-candidate.v1",
            "scope": "new-boot operational candidate only; no physical retirement",
            "device": "0000:01:00.0",
            "boot_id": "boot-1",
            "operational_candidate": True,
            "physical_retirement_certified": False,
            "recovery_admitted": False,
            "journal_sha256": ksha,
            "incident_evidence": [],
        }
        rpath = boot_dir / "receipt.json"
        rraw = json.dumps(receipt).encode()
        rpath.write_bytes(rraw)
        state = {
            "schema": "x369.device-lease.v1",
            "status": "blocked",
            "device": "0000:01:00.0",
            "boot_id": "boot-1",
            "pid": 9999999,
            "attempt_id": "att-1",
            "stage": stage,
            "exit_returncode": rc,
            "exit_observed_ns": 123,
            "physical_retirement_certified": False,
            "requires_passive_observer": True,
            "cold_boot_receipt": {
                "path": str(rpath),
                "sha256": hashlib.sha256(rraw).hexdigest(),
                "checker_head": lease_mod.NEW_BOOT_CHECKER_HEAD,
                "checker_blob": lease_mod.NEW_BOOT_CHECKER_BLOB,
            },
            "kernel_observation": {
                "complete": True,
                "observer_session_id": "obs-1",
                "end_cursor": "cur-1",
                "fault_lines": list(fault_lines),
            },
        }
        lease = lease_mod.DeviceLease(root, "0000:01:00.0", "boot-1")
        lease.state.write_text(json.dumps(state))
        return lease, tmp

    def test_requalify_userspace_radv_segv_accepts_clean_build_crash(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            lease, _ = self._setup_lease(tmp)
            with mock.patch.object(lease_mod, "operational_boot_scope", return_value=True), \
                 mock.patch.object(lease_mod, "kernel_full_boot", return_value={"rows": 0, "fault_lines": []}), \
                 mock.patch.object(lease_mod, "kernel_since", return_value={"complete": True, "fault_lines": []}):
                row = lease.requalify_userspace_radv_segv(
                    accept_userspace_radv_segv_risk=True,
                    proc_root=tmp / "proc",
                    kfd_proc_root=tmp / "kfd",
                    pci_root=tmp / "pci",
                )
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["stage"], "same_boot_userspace_radv_segv_requalified")
            self.assertFalse(row["physical_retirement_certified"])

    def test_requalify_userspace_radv_segv_refuses_kernel_fault_or_wrong_stage(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            lease, _ = self._setup_lease(tmp, stage="topk_benchmark")
            with self.assertRaises(ValueError):
                lease.requalify_userspace_radv_segv(
                    accept_userspace_radv_segv_risk=True,
                    proc_root=tmp / "proc",
                    kfd_proc_root=tmp / "kfd",
                    pci_root=tmp / "pci",
                )


if __name__ == "__main__":
    unittest.main()
