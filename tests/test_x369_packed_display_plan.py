"""Pure candidate registration checks; no device or lease operations."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts.x369_packed_display_plan import runtime_identity,validate_packet_extent

class CandidatePlan(unittest.TestCase):
    def test_packet_mass(self):
        p=dict(schema="x369.credit-batch.v2",vocab=2048,width=384,digits=7,windows=256,
            transitions=512,counts=([256]+[0]*8+[256]+[0]*26)*7)
        validate_packet_extent(p)
        for field,value in [("windows",257),("width",192),("schema","x369.credit-batch.v1"),
                ("transitions",513),("counts",p["counts"][:-1])]:
            with self.assertRaises(ValueError):validate_packet_extent(dict(p,**{field:value}))
        q=dict(p,counts=p["counts"][:]);q["counts"][0]-=1
        with self.assertRaises(ValueError):validate_packet_extent(q)
    def test_one_shot_mass_and_scope(self):
        for n in (256,131072,1_000_000):
            p=dict(schema="x369.credit-batch.v2",vocab=2048,width=384,digits=7,windows=n,
                transitions=2*n,counts=([n]+[0]*8+[n]+[0]*26)*7)
            validate_packet_extent(p,n,one_shot=True)
            if n>256:
                with self.assertRaises(ValueError):validate_packet_extent(p,n)
            p["counts"][0]-=1
            with self.assertRaises(ValueError):validate_packet_extent(p,n,one_shot=True)
        n=1_000_001
        p=dict(schema="x369.credit-batch.v2",vocab=2048,width=384,digits=7,windows=n,
            transitions=2*n,counts=([n]+[0]*8+[n]+[0]*26)*7)
        with self.assertRaises(ValueError):validate_packet_extent(p,n,one_shot=True)
    def test_runtime_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);driver=p/"radv.so";icd=p/"radv.json"
            driver.write_bytes(b"fixture, not a real driver")
            digest=hashlib.sha256(driver.read_bytes()).hexdigest()
            icd.write_text(json.dumps({"ICD":{"library_path":str(driver)}}))
            env={"VK_DRIVER_FILES":str(icd)}
            self.assertFalse(runtime_identity(icd,driver,digest,env,require_nix=False)["loaded_library_verified"])
            with self.assertRaises(ValueError):runtime_identity(icd,driver,digest,env)
            for bad in ({},dict(env,RADV_QUEUE_DISABLE="1"),dict(env,LD_PRELOAD="x"),
                        dict(env,VK_ICD_FILENAMES="different")):
                with self.assertRaises(ValueError):runtime_identity(icd,driver,digest,bad,require_nix=False)
            driver.write_bytes(b"changed")
            with self.assertRaises(ValueError):runtime_identity(icd,driver,digest,env,require_nix=False)

if __name__=="__main__":unittest.main()
