import hashlib,json,tempfile,unittest
from pathlib import Path
from scripts.x369_tinystories_duration_source import targets,window_digest,MIN_RATE

class DurationSource(unittest.TestCase):
    def test_floor_targets(self):
        q=targets(64)
        self.assertEqual(q["15"]["transitions"],810000)
        self.assertEqual(q["30"]["transitions"],1620000)
        self.assertEqual(q["60"]["transitions"],3240000)
        self.assertEqual(q["15"]["windows"],12858)
        self.assertEqual(q["30"]["windows"],25715)
        self.assertEqual(q["60"]["windows"],51429)
        self.assertEqual(MIN_RATE,900)
    def test_window_digest_is_u16_canonical(self):
        a=window_digest([1,256,2047])
        b=hashlib.sha256(b"\x01\x00\x00\x01\xff\x07").digest()
        self.assertEqual(a,b)
if __name__=="__main__":unittest.main()
