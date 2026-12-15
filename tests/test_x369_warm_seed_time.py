import unittest
from scripts.x369_warm_seed_time import join

def receipt(t,e,r):
    return dict(schema="x369.historical-seed-intervention.v1",training_steps=0,
                release_admitted=False,step=t,checkpoint_sha256=str(t),
                phase_manifest_sha256="m",arm={"seed":41},contexts=2,null_seed=719,
                seed=dict(constructed_basis=[["1","0"]],constructed_coordinates=[["1"],["0"]],
                          historical_basis=[[str(e),str(r)]]),
                split=dict(equivariant_basis=[[str(e),"0"]],retained_residual=[["0",str(r)]],
                           original_energy=str(e*e+r*r),equivariant_energy=str(e*e),
                           residual_energy=str(r*r)),scores={})

class WarmTime(unittest.TestCase):
    def test_delta(self):
        r=join([receipt(1,1,2),receipt(10,4,6)],[1,5,10])
        self.assertEqual(r["missing_steps"],[5])
        self.assertEqual(r["records"][1]["change"]["total_delta_energy"],"25")
        self.assertFalse(r["learning_speed_identified"])
    def test_mixed_arm(self):
        a,b=receipt(1,1,2),receipt(10,4,6)
        b["arm"]={"seed":42}
        with self.assertRaisesRegex(ValueError,"chart"):join([a,b],[1,10])
