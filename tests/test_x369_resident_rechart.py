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


    def test_exhaustive_rechart_and_source_corruptions(self):
        from fractions import Fraction
        from itertools import product
        paths=bad=steps=0
        for heading in range(4):
            maze=Maze("train-a","train",("#####","#S.G#","#...#","#####"),heading)
            for actions in product(range(6),repeat=4):
                arena=Arena(maze);word=[];terms=[]
                for action in actions:
                    obs=arena.observe();after,done=arena.step(ACTIONS[action])
                    pred=[(i%5)/4 for i in range(len(after))]
                    word.append(dict(step=len(word),obs=obs,action=action,next_obs=after,
                        terminal=done,predicted_next=pred))
                    terms.extend((Fraction(i%5,4)-y)**2 for i,y in enumerate(after))
                    if done:break
                q=replay_word(maze,word,arena.score(),4)
                self.assertAlmostEqual(q["brier"],float(sum(terms)/len(terms)),places=15)
                paths+=1
                for field,v in (("next_obs",(1-word[0]["next_obs"][0],*word[0]["next_obs"][1:])),
                    ("terminal",not word[0]["terminal"]),("action",True),("predicted_next",[float("nan")]*13)):
                    altered=copy.deepcopy(word);altered[0][field]=v
                    with self.assertRaises(ValueError):replay_word(maze,altered,arena.score(),4)
                    bad+=1
        low=dict(arm="baseline",process_weight=0);high=dict(arm="full_ooda",process_weight=.25)
        for mode,lower,upper in product(("adaptive","sham"),(0,.125,.25),(.5,.75,1)):
            p=dict(mode=mode,lower=lower,upper=upper,process_weight=.25)
            for vals in product((0,lower,(lower+upper)/2,upper,1),repeat=4):
                prior=low;expected=0
                for v in vals:
                    q=assessment_decision(p,prior,dict(brier=v))
                    recommended=1 if v>=upper else 0 if v<=lower else expected
                    actual=recommended if mode=="adaptive" else 0
                    self.assertEqual(q["recommended"],[low,high][recommended])
                    self.assertEqual(q["chosen"],[low,high][actual])
                    self.assertEqual(q["changed"],actual!=expected)
                    expected=actual;prior=q["chosen"];steps+=1
        self.assertEqual((paths,bad,steps),(5184,20736,45000))
