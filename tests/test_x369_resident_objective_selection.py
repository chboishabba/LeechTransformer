import unittest
import torch
from models.x369_embodied_eligibility import choose_objective_update

class ObjectiveSelection(unittest.TestCase):
    def test_same_origin_outer_winner_and_refusal(self):
        p=torch.nn.Parameter(torch.tensor([0.],dtype=torch.float64))
        candidates=[dict(arm="baseline",process_weight=0),dict(arm="full_ooda",process_weight=.25)]
        def propose(c):
            self.assertEqual(float(p),0.)
            p.fill_(1 if c["arm"]=="baseline" else 2)
            return dict(trial=dict(accepted=True),eligibility=None)
        def assess():return dict(loss=(float(p)-2)**2,target_tokens=1)
        q=choose_objective_update(p,candidates,propose,assess)
        self.assertTrue(q["accepted"]);self.assertEqual(q["selected_index"],1)
        self.assertEqual(q["outer_calls"],4);self.assertEqual(float(p),2.)
        with torch.no_grad():p.zero_()
        seen=[]
        def unstable():
            v=float(p);seen.append(v)
            return dict(loss=(v-2)**2+(10 if seen.count(v)>1 else 0),target_tokens=1)
        q=choose_objective_update(p,candidates,propose,unstable)
        self.assertFalse(q["accepted"]);self.assertEqual(float(p),0.)
        def failure(c):
            p.fill_(8);raise TimeoutError()
        with self.assertRaises(TimeoutError):choose_objective_update(p,candidates,failure,assess)
        self.assertEqual(float(p),0.)
    def test_inner_refusal_and_tie_keep_incumbent(self):
        p=torch.nn.Parameter(torch.tensor([0.]))
        def propose(c):return dict(trial=dict(accepted=False),eligibility=None)
        q=choose_objective_update(p,[{},{}],propose,lambda:dict(loss=1.))
        self.assertFalse(q["accepted"]);self.assertEqual(q["outer_calls"],1)
        def equal(c):
            p.fill_(1);return dict(trial=dict(accepted=True),eligibility=None)
        q=choose_objective_update(p,[{},{}],equal,lambda:dict(loss=1.))
        self.assertFalse(q["accepted"]);self.assertEqual(q["outer_calls"],3)
        self.assertEqual(float(p),0.)
