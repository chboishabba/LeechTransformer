"""CPU-only shared discovery workspace and exact staged commit controls."""
import unittest
import struct
import numpy as np
from scripts.x369_history_chain import run_acquisition

def shard(score,decision,ss,ds,tag,pages=1):
    return (dict(packet=dict(tag=tag,n=score,m=decision,pages=pages),score_start=ss,decision_start=ds),
        dict(score_rows=score,decision_rows=decision,discovery_pages=pages))

def extent(shards):
    s=sum(e["score_rows"] for _,e in shards);d=sum(e["decision_rows"] for _,e in shards)
    return dict(score_rows=s,decision_rows=d,candidate_count=s+d,discovery_shards=len(shards),
        discovery_pages=sum(e["discovery_pages"] for _,e in shards))

class FakeResident:
    def __init__(self,p):
        self.p=p;self.calls=[];self.fail=None
    def part(self,p,fresh):
        self.calls.append(p["tag"]);n=p["n"];m=p["m"]
        data=np.array([[p["tag"],1,i] for i in range(m)],dtype="<u4")
        q=dict(outputs=[data],histories=[],submissions=p["pages"],fence_waits=p["pages"],
            discovery_workspace_builds=int(fresh),discovery_full_table_readbacks=0,
            discovery_terminal_decision_readbacks=1,discovery_readback_mode="terminal-decisions",
            discovery_score_rows=n,discovery_decision_rows=m,
            host_upload_copy_bytes=32,host_readback_copy_bytes=12*m,
            allocated_payload_bytes=2048,submit_to_fence_ms=1.,wall_ms=2.)
        if self.fail is not None:q[self.fail]=999
        return q
    def run(self):return self.part(self.p,True)
    def run_next_discovery(self,p):return self.part(p,False)

class ChainWorkspaceTests(unittest.TestCase):
    def test_same_workspace_two_acquisitions_fresh_score_prefixes(self):
        first=[shard(2,1,0,0,11,2),shard(1,2,2,1,12)]
        second=[shard(1,1,0,0,21),shard(3,0,1,1,22)]
        built=[];stages=[]
        def create(p):
            r=FakeResident(p);built.append(r);return r
        r,y,c=run_acquisition(None,create,first,extent(first),stages.append)
        self.assertEqual(y.tolist(),[[11,1,0],[12,1,0],[12,1,1]])
        self.assertEqual(c["discovery_workspace_builds"],1)
        self.assertEqual(c["fence_waits"],3)
        r2,z,d=run_acquisition(r,create,second,extent(second),stages.append)
        self.assertIs(r,r2);self.assertEqual(len(built),1)
        self.assertEqual(r.calls,[11,12,21,22])
        self.assertEqual(z.tolist(),[[21,1,0]])
        self.assertEqual(d["discovery_workspace_builds"],0)
        self.assertEqual(d["discovery_full_table_readbacks"],0)
        self.assertEqual(d["discovery_terminal_decision_readbacks"],2)
        self.assertEqual(stages.count("resident_x369_build"),1)
    def test_bad_fence_or_readback_stops_before_next_shard(self):
        rows=[shard(1,1,0,0,1),shard(1,1,1,1,2)]
        for key in ("fence_waits","discovery_workspace_builds","discovery_terminal_decision_readbacks","host_readback_copy_bytes"):
            r=FakeResident(rows[0][0]["packet"]);r.fail=key
            with self.subTest(key=key),self.assertRaises(ValueError):
                run_acquisition(r,lambda p:self.fail("rebuild"),rows,extent(rows),lambda s:None)
            self.assertEqual(r.calls,[1])
    def test_incorrect_total_coverage_refuses(self):
        rows=[shard(1,1,0,0,1)]
        with self.assertRaises(ValueError):
            run_acquisition(None,FakeResident,rows,dict(extent(rows),candidate_count=3),lambda s:None)

class SealedCommitTests(unittest.TestCase):
    def test_actual_table_is_required_before_publication(self):
        import hashlib,json,tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.x369_history_chain import PREVIEW_FILES,commit_sealed
        def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);proof=d/"proof";proof.mkdir();out=d/"output";out.mkdir()
            cp=d/"parent.x369";cp.write_bytes(b"old model");cp.with_suffix(".credit").write_bytes(b"old credit")
            delta=d/"delta.tokens";delta.write_bytes(b"delta")
            dev=d/"development.tokens";dev.write_bytes(b"dev")
            decisions=out/"gpu-history-decisions.u32"
            for name in PREVIEW_FILES:(proof/name).write_bytes(name.encode())
            expected=proof/"expected-table.u32"
            expected.write_bytes(struct.pack("<III",0x58334450,1,1)+b"A"*12+b"B"*12)
            (proof/"expected-decisions.u32").write_bytes(b"B"*12)
            decisions.write_bytes(b"B"*12)
            pin={key:sha(proof/name) for name,key in PREVIEW_FILES.items()}
            pin.update(input_model_sha256=sha(cp),input_credit_sha256=sha(cp.with_suffix(".credit")),
                input_delta_sha256=sha(delta),input_dev_sha256=sha(dev),stream_credit_audit={"test":1},
                input_feature_cache_sha256=None,feature_cache_audit={"test":2},
                expected_score_rows=1,expected_decision_rows=1)
            m={"extension":{"new_transitions":4,"new_asset_groups":1}}
            a=SimpleNamespace(generation_prepared=d)
            def native(cmd,timeout):
                import subprocess
                full=Path(cmd[-2]).read_bytes();actual=Path(cmd[-1]).read_bytes()
                if actual!=full[-12:]:raise subprocess.CalledProcessError(1,cmd)
                return json.dumps(dict(schema="x369.sealed-device-decisions.v1",
                    decision_rows=1,bytes=12,terminal_decision_parity=True)).encode()
            with patch("scripts.x369_history_chain.verify_preview"),patch("scripts.x369_history_chain.subprocess.check_output",side_effect=native):
                args=(a,"binary",m,delta,cp,decisions,out,proof,pin,{"decision_rows":1},lambda:(m,delta,cp))
                decisions.write_bytes(b"X"+b"B"*11)
                import subprocess
                with self.assertRaises(subprocess.CalledProcessError):commit_sealed(*args)
                self.assertFalse((out/"weld-model.x369").exists())
                decisions.write_bytes(b"B"*12);delta.write_bytes(b"tampered")
                with self.assertRaises(ValueError):commit_sealed(*args)
                self.assertFalse((out/"weld-model.x369").exists())
                delta.write_bytes(b"delta")
                q=commit_sealed(*args)
                self.assertEqual(q["commit_mode"],"sealed_terminal_decisions")
                self.assertTrue(q["terminal_decision_parity"])
                self.assertFalse(q["full_score_parity"])
                self.assertEqual(sha(out/"weld-model.x369"),pin["model_sha256"])
                self.assertEqual(sha(out/"weld-model.credit"),pin["credit_sha256"])
                self.assertEqual(sha(out/"weld-model.features"),pin["feature_cache_sha256"])

if __name__=="__main__":unittest.main()
