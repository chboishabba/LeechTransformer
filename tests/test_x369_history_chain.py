"""CPU-only shared discovery workspace and exact staged commit controls."""
import unittest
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
        data=np.array([[p["tag"],0,i] for i in range(n)]+[[p["tag"],1,i] for i in range(m)],dtype="<u4")
        q=dict(outputs=[data],histories=[],submissions=p["pages"],fence_waits=p["pages"],
            discovery_workspace_builds=int(fresh),discovery_full_table_readbacks=1,
            host_upload_copy_bytes=32,host_readback_copy_bytes=12*(n+m),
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
        self.assertEqual(y.tolist(),[[11,0,0],[11,0,1],[12,0,0],[11,1,0],[12,1,0],[12,1,1]])
        self.assertEqual(c["discovery_workspace_builds"],1)
        self.assertEqual(c["fence_waits"],3)
        r2,z,d=run_acquisition(r,create,second,extent(second),stages.append)
        self.assertIs(r,r2);self.assertEqual(len(built),1)
        self.assertEqual(r.calls,[11,12,21,22])
        self.assertEqual(z.tolist(),[[21,0,0],[22,0,0],[22,0,1],[22,0,2],[21,1,0]])
        self.assertEqual(d["discovery_workspace_builds"],0)
        self.assertEqual(d["discovery_full_table_readbacks"],2)
        self.assertEqual(stages.count("resident_x369_build"),1)
    def test_bad_fence_or_readback_stops_before_next_shard(self):
        rows=[shard(1,1,0,0,1),shard(1,1,1,1,2)]
        for key in ("fence_waits","discovery_workspace_builds","discovery_full_table_readbacks","host_readback_copy_bytes"):
            r=FakeResident(rows[0][0]["packet"]);r.fail=key
            with self.subTest(key=key),self.assertRaises(ValueError):
                run_acquisition(r,lambda p:self.fail("rebuild"),rows,extent(rows),lambda s:None)
            self.assertEqual(r.calls,[1])
    def test_incorrect_total_coverage_refuses(self):
        rows=[shard(1,1,0,0,1)]
        with self.assertRaises(ValueError):
            run_acquisition(None,FakeResident,rows,dict(extent(rows),candidate_count=3),lambda s:None)

if __name__=="__main__":unittest.main()
