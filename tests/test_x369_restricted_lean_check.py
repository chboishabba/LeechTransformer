import unittest
from scripts.x369_restricted_lean_check import build,axiom_report
from scripts.x369_formal_completion import canonical
from scripts.x369_corpus_admission import digest
class LeanBoundary(unittest.TestCase):
    def test_fixed_tactics_only(self):
        t=dict(id="a",family="lean",mode="proof-body")
        raw=b"theorem x369_checked_goal : True := by\n  __X369_TACTIC__\n"
        h=digest(canonical(t))
        p=dict(schema="x369.reviewed-lean-goal.v1",task_sha256=h,
               reviewed_standalone_goal=True,template_sha256=digest(raw))
        c=dict(id="a",task_sha256=h,answer="trivial")
        self.assertIn(b"  trivial\n",build(t,c,p,raw))
        c["answer"]="trivial\n#eval 1"
        self.assertIsNone(build(t,c,p,raw))
    def test_axiom_gate(self):
        self.assertEqual(axiom_report("'x369_checked_goal' depends on axioms: [propext]","",0,["propext"])["status"],"restricted_goal_checked")
        self.assertEqual(axiom_report("'x369_checked_goal' depends on axioms: [sorryAx]","",0,[])["status"],"rejected_axioms")
        self.assertEqual(axiom_report("fake","",0,[])["status"],"unrecognized_checker_output")
        self.assertEqual(axiom_report("","error",1,[])["status"],"rejected_process")
