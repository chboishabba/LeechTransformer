"""CPU-only recorded setup resource accounting."""
import unittest
from scripts.x369_dispatch_plan import setup_inventory
class SetupInventory(unittest.TestCase):
    def test_preserve_occurrences_and_distinct_bindings(self):
        def stage(shader,names,push="00000000"):
            return dict(shader=shader,push_hex=push,ports=[dict(name=n) for n in names])
        a=stage("x",["a","b"]);b=stage("y",["a","b"]);c=stage("x",["b","a"])
        d=stage("x",["a","b"],"0000000000000000")
        self.assertEqual(setup_inventory([dict(stages=[a,b,c,d,a]),dict(stages=[])]),
            dict(descriptor_requests=5,descriptor_creates=3,layout_requests=3,layout_creates=2,
                 command_pool_requests=2,command_pool_creates=1))
