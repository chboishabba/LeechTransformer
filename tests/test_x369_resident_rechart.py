import copy,unittest
from scripts.x369_egocentric_maze import Maze,Arena,ACTIONS,FEATURES,replay_word,assessment_decision

class ResidentRechart(unittest.TestCase):
    def word(self,actions,prediction):
        maze=Maze("a","train",("#####","#S.G#","#...#","#####"),1)
        arena=Arena(maze);records=[]
        for action in actions:
            obs=arena.observe();after,terminal=arena.step(ACTIONS[action])
            records.append(dict(step=len(records),obs=obs,action=action,next_obs=after,
                terminal=terminal,predicted_next=prediction(after)))
            if terminal:break
        return maze,records,arena.score()
    def test_environment_and_prediction_reliability(self):
        maze,word,score=self.word([2,2],lambda y:list(y))
        self.assertEqual(replay_word(maze,word,score,2)["brier"],0)
        maze,word,score=self.word([2,2],lambda y:[1-x for x in y])
        self.assertEqual(replay_word(maze,word,score,2)["brier"],1)
        for field,value in (("next_obs",[0]*len(FEATURES)),("step",7),("terminal",True),
                            ("action",True),("predicted_next",[float("nan")]*len(FEATURES))):
            bad=copy.deepcopy(word);bad[0][field]=value
            with self.assertRaises(ValueError):replay_word(maze,bad,score,2)
        with self.assertRaises(ValueError):replay_word(maze,word[:1],score,2)
    def test_hysteresis_and_sham(self):
        low=dict(arm="baseline",process_weight=0);high=dict(arm="full_ooda",process_weight=.25)
        policy=dict(mode="adaptive",lower=.1,upper=.3,process_weight=.25)
        prior=low;out=[]
        for v in (.3,.2,.1,.2,.31):
            q=assessment_decision(policy,prior,dict(brier=v));prior=q["chosen"];out.append(prior)
        self.assertEqual(out,[high,high,low,low,high])
        self.assertEqual(assessment_decision(dict(policy,mode="sham"),low,dict(brier=1))["chosen"],low)
