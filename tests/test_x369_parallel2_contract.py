import struct,unittest
from scripts.x369_parallel2_contract import parallel2_extents,SHARED_BYTES
class Contract(unittest.TestCase):
    def push(self,**changes):
        p=dict(B=64,T=63,D=192,E=4,K=2,W=384,R=64,cap=1.,start=32,count=16,capture=0)
        p.update(changes)
        return struct.pack("<7If3I",*p.values())
    def test_extents(self):
        w=parallel2_extents(self.push(),(64,1,1))
        self.assertEqual(w[0],64*63*192)
        self.assertEqual(w[1],6*192+1+4+4*(3*192*384+384+192+4*192*64+192))
        self.assertEqual(w[7],1)
        self.assertEqual(parallel2_extents(self.push(capture=1),(64,1,1))[7],64*63*6*192)
        self.assertEqual(SHARED_BYTES,22112)
    def test_rejects(self):
        for changes in (dict(E=17),dict(K=1),dict(W=1537),dict(R=193),dict(start=63),dict(count=32),dict(capture=2),dict(B=2**31)):
            with self.assertRaises(ValueError):parallel2_extents(self.push(**changes),(changes.get("B",64),1,1))
        with self.assertRaises(ValueError):parallel2_extents(self.push(),(63,1,1))
