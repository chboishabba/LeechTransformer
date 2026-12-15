import copy,unittest
from scripts.x369_run_resident_rechart_pair import validate_pair,next_action

class MatchedRechartPair(unittest.TestCase):
    def test_exact_only_intervention(self):
        a=dict(schema="x369.connectome-maze.v1",carrier="compact",learning="forward",
               train_schedule=[0],evaluation_schedule=[1,2],language_retention={"pin":"a"},
               objective_selection=dict(assessment_rechart=dict(mode="adaptive",lower=.1,upper=.3)),seed=1)
        b=copy.deepcopy(a);b["objective_selection"]["assessment_rechart"]["mode"]="sham"
        self.assertTrue(validate_pair(a,b))
        for key,value in (("seed",2),("train_schedule",[1]),("language_retention",{"pin":"b"})):
            q=dict(b,**{key:value})
            with self.assertRaises(ValueError):validate_pair(a,q)
        q=copy.deepcopy(b);q["objective_selection"]["assessment_rechart"]["upper"]=.4
        with self.assertRaises(ValueError):validate_pair(a,q)
    def test_no_evaluation_until_both_training_complete(self):
        incomplete=dict(complete=False,records=[],evaluation_complete=False)
        complete=dict(complete=True,records=[{}],evaluation_complete=False)
        self.assertEqual(next_action(dict(adaptive=complete,sham=incomplete),{}),("sham","train",0))
        self.assertEqual(next_action(dict(adaptive=complete,sham=complete),{}),("adaptive","evaluate",1))
        done=dict(complete,evaluation_complete=True)
        lang=dict(milestones=[dict(complete=False,revision=0)])
        self.assertEqual(next_action(dict(adaptive=done,sham=done),dict(adaptive=lang,sham=lang)),
                         ("adaptive","language-evaluate",0))
