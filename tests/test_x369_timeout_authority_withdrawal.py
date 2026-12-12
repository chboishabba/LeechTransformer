"""CPU-only regressions for withdrawn same-boot timeout authority."""
import json,tempfile,unittest
from pathlib import Path
from scripts.x369_device_lease import Lease

class WithdrawnTimeoutAuthority(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.device="0000:01:00.0";self.boot="boot-a"
        self.lease=Lease(self.root,self.device,self.boot)
        self.row=dict(status="complete",device=self.device,boot_id=self.boot,physical_retirement_certified=False)
    def write(self,row):
        self.lease.state.write_text(json.dumps(row))
    def test_flagged_completion_refused(self):
        self.write(dict(self.row,setup_only_requalified=True))
        with self.assertRaisesRegex(ValueError,"withdrawn"):self.lease.check()
    def test_archived_scope_survives_dropped_fields(self):
        self.write(self.row)
        p=self.root/"same-boot-timeout-requal-example";p.mkdir()
        (p/"receipt.json").write_text(json.dumps(dict(schema="x369.same-boot-presubmission-timeout-requal.v1",
            device=self.device,boot_id=self.boot)))
        with self.assertRaisesRegex(ValueError,"blocks this OS lifetime"):self.lease.check()
        # An archive alone never admits a new boot; ordinary lease rules apply.
        next_lease=Lease(self.root,self.device,"boot-b")
        with self.assertRaises(ValueError):next_lease.check()
        self.write(dict(self.row,boot_id="boot-b"))
        next_lease.check()
    def test_requalification_refuses_without_mutation(self):
        self.write(dict(self.row,status="blocked"))
        before=self.lease.state.read_bytes()
        with self.assertRaisesRegex(ValueError,"withdrawn"):
            self.lease.requalify_presubmission_timeout(accept_sigkill_teardown_risk=True)
        self.assertEqual(self.lease.state.read_bytes(),before)
    def test_ordinary_complete_unaffected(self):
        self.write(self.row);self.lease.check()
