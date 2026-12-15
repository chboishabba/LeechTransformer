"""CPU-only pinned passive capture contract, without GPU or real collectors."""
import json,tempfile,unittest
from pathlib import Path
from scripts.x369_gfx803_observer import audit_capture,pinned_source,last_sample

def row(seq,t):
    return dict(event="host_sample",boot_id="b",seq=seq,monotonic_ns=t,end_ns=t+1,
        dropped_before=0,raw={"pressure/memory":"some","meminfo":"mem","stat":"cpu"})
def write(path,rows):
    path.write_text("".join(json.dumps(x)+"\n" for x in rows))
class Observation(unittest.TestCase):
    def test_closed_contiguous_capture(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"host.jsonl"
            write(p,[row(0,100),row(1,1_000_000_100),
                dict(event="host_capture_end",samples_attempted=2,dropped=0)])
            q=audit_capture(p,"b",200,1_100_000_000)
            self.assertTrue(q["host_observation_complete"]);self.assertEqual(q["samples"],2)
    def test_gap_or_wrong_boot_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"host.jsonl"
            write(p,[row(0,100),row(1,4_000_000_100),
                dict(event="host_capture_end",samples_attempted=2,dropped=0)])
            with self.assertRaisesRegex(ValueError,"coverage gap"):audit_capture(p,"b",200,4_100_000_000)
            with self.assertRaisesRegex(ValueError,"incomplete passive"):audit_capture(p,"other",200,4_100_000_000)
    def test_partial_final_line_is_not_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"host.jsonl";write(p,[row(0,100)])
            with p.open("a") as f:f.write("{")
            self.assertEqual(last_sample(p)["seq"],0)
            with self.assertRaisesRegex(ValueError,"partial"):audit_capture(p,"b",100,200)
    def test_source_pin_must_be_literal_commit(self):
        with self.assertRaisesRegex(ValueError,"exact gfx803"):pinned_source(Path("."),"master")
if __name__=="__main__":unittest.main()
