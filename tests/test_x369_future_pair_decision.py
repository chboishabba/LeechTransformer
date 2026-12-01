import copy,json,unittest
from scripts.x369_future_pair_decision import search_pair,verify_pair

class PairDecision(unittest.TestCase):
    def check(self,step,chart,budget,trit):
        controls=("tick",)
        r=search_pair(0,1,controls,chart,step,budget=budget)
        r=json.loads(json.dumps(r))
        self.assertEqual(r["trit"],trit)
        q=verify_pair(r,0,1,controls,chart,step)
        self.assertEqual(q["trit"],trit)
        return r,q

    def test_delayed_hit(self):
        r,q=self.check(lambda h,u:(h==3,(h+2)%4),lambda h:0,4,1)
        self.assertEqual(q["separator_word_indices"],[0,0])

    def test_closed_relation(self):
        r,q=self.check(lambda h,u:(0,1-h),lambda h:0,4,-1)
        self.assertTrue(q["closed_pair_relation"])
        forged=copy.deepcopy(r);forged["edges"].pop()
        with self.assertRaises(ValueError):verify_pair(forged,0,1,("tick",),lambda h:0,lambda h,u:(0,1-h))

    def test_open_frontier(self):
        r,q=self.check(lambda h,u:(0,h+2),lambda h:0,4,0)
        self.assertTrue(r["frontier"])
        forged=copy.deepcopy(r);forged["trit"]=-1
        with self.assertRaises(ValueError):verify_pair(forged,0,1,("tick",),lambda h:0,lambda h,u:(0,h+2))

    def test_chart_target_and_multiple_controls(self):
        step=lambda h,u:(0,h+int(u=="advance"))
        chart=lambda h:h//2
        r=search_pair(0,1,("hold","advance"),chart,step,budget=4)
        q=verify_pair(r,0,1,("hold","advance"),chart,step)
        self.assertEqual(q["trit"],1);self.assertEqual(q["separator_word_indices"],[1])


    def test_resume_reopens_prior_and_advances_exact_frontier(self):
        step=lambda h,u:(h==3,(h+2)%4)
        chart=lambda h:0;controls=("tick",)
        p=search_pair(0,1,controls,chart,step,budget=1)
        self.assertEqual(p["trit"],0)
        p=json.loads(json.dumps(p))
        q=search_pair(0,1,controls,chart,step,budget=1,prior=p)
        self.assertEqual(q["trit"],1)
        self.assertEqual(q["edges"][:1],p["edges"])
        self.assertEqual(verify_pair(q,0,1,controls,chart,step)["separator_word_indices"],[0,0])
        bad=copy.deepcopy(p);bad["frontier"]=[]
        with self.assertRaises(ValueError):search_pair(0,1,controls,chart,step,budget=1,prior=bad)
