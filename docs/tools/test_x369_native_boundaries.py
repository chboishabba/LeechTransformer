import unittest
from x369_native_crash_audit import classify,INCIDENT_BOOT,INCIDENT_SOURCE,RADV
from run_dashi_fourier_supervised import result_check
class NativeBoundaries(unittest.TestCase):
    def test_crash_never_admits(self):
        state=dict(status="blocked",boot_id=INCIDENT_BOOT,pid=6415,exit_returncode=-11,
            source_head=INCIDENT_SOURCE,physical_retirement_certified=False)
        summary=dict(pid=6415,boot_id=INCIDENT_BOOT,dashiCORE_head=INCIDENT_SOURCE,radv_sha256=RADV,
            python_call_boundary="ResidentFourier -> vkCreateComputePipelines")
        q=classify(state,summary)
        self.assertFalse(q["same_boot_admitted"]);self.assertFalse(q["physical_retirement_certified"])
        for key,value in (("pid",1),("exit_returncode",0),("status","complete")):
            with self.assertRaises(ValueError):classify(dict(state,**{key:value}),summary)
    def test_original_receiver(self):
        a=dict(status="PASS",backend="vulkan",dtype="complex128",checks=18,refusals=22,max_relative_l2=1e-13)
        self.assertEqual(result_check(a,27,True),a)
        for key,value in (("backend","cpu"),("checks",17),("refusals",21),("max_relative_l2",4e-12),("dtype","complex64")):
            with self.assertRaises(ValueError):result_check(dict(a,**{key:value}),27,True)
