"""Synthetic receipt boundary tests; native continuity still required."""
import json,tempfile,unittest
from pathlib import Path
from scripts.x369_geometric_p0 import segment_start,segment_schedule,chain
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha

class Segments(unittest.TestCase):
    def test_absolute_schedule(self):
        self.assertEqual(segment_schedule(4,20,4),[8,12,16,20])
        self.assertEqual(segment_schedule(20,31,4),[24,28,31])
        self.assertEqual(segment_start({}),0)
        self.assertEqual(segment_start({"continuation":{"step":20}}),20)
        with self.assertRaises(ValueError):segment_schedule(20,20,4)
    def test_parent_boundary_chain(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td)
            r=dict(continuation={"step":4},schedule=[6,8],initial_model_sha256="parent")
            mp=d/"registration.json";mp.write_text(json.dumps(r))
            self.assertEqual(chain(d,r),(4,None))
            def publish(t,prev,before,after,trace):
                cp=d/f"step_{t:06d}.pt";cp.write_bytes(str(t).encode())
                rp=d/f"receipt_{t:06d}.json"
                rp.write_text(json.dumps(dict(registration_sha256=sha(mp),start_step=prev,
                    step=t,before_model_sha256=before,model_sha256=after,
                    checkpoint_sha256=sha(cp),trace=trace)))
            publish(6,4,"parent","six",list(range(6)))
            self.assertEqual(chain(d,r)[0],6)
            publish(8,6,"six","eight",list(range(8)))
            self.assertEqual(chain(d,r)[0],8)
            publish(8,6,"wrong","eight",list(range(8)))
            with self.assertRaises(ValueError):chain(d,r)
