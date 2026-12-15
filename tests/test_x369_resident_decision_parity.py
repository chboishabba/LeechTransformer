"""Decision parity excludes work telemetry, not source numeric decisions."""
import copy,unittest
from scripts.x369_resume_parity import match_learning_decisions
class DecisionParity(unittest.TestCase):
    def test_decisions_not_clocks(self):
        a=dict(trace=[dict(step=1,row_indices=[1],target_tokens=3,accepted=True,
            objective_before=2.,objective_after=1.,seconds=4.,
            native_proposal=dict(kind="native",terminal="verified_improvement",
                trials=[dict(sign=1,changed=True,status="accepted",source_objective=1.,
                    native_objective=1.01,resident_coordinate_patch=True)]))])
        b=copy.deepcopy(a)
        b["trace"][0]["seconds"]=10.
        b["trace"][0]["native_proposal"]["trials"][0]["resident_coordinate_patch"]=False
        self.assertTrue(match_learning_decisions(a,b))
        b["trace"][0]["native_proposal"]["trials"][0]["source_objective"]=1.001
        self.assertFalse(match_learning_decisions(a,b))
if __name__=="__main__":unittest.main()
