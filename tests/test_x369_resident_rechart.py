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


    def test_actual_serialized_rechart_chain(self):
        import hashlib,json,tempfile
        from pathlib import Path
        import torch
        from scripts.x369_audit_resident_maze_chain import audit
        def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
        train=Maze("a","train",("#####","#S.G#","#...#","#####"),1)
        assessment=Maze("b","train",("######","#S..G#","#....#","######"),1)
        low=dict(arm="baseline",process_weight=0);high=dict(arm="full_ooda",process_weight=.25)
        cs=[low,high];policy=dict(mode="adaptive",lower=.1,upper=.3,process_weight=.25)
        s=dict(arm="baseline",learning="forward",max_steps=2,train_schedule=[0]*3,
            evaluation_schedule=[],mazes=[dict(family=m.family,split=m.split,grid=m.grid,heading=m.heading)
                                         for m in (train,assessment)],
            objective_selection=dict(candidates=cs,assessment=low,assessment_schedule=[1]*3,
                                     assessment_rechart=policy))
        def word(maze,error):
            arena=Arena(maze);records=[]
            for _ in range(2):
                obs=arena.observe();after,done=arena.step("up")
                records.append(dict(step=len(records),obs=obs,action=2,next_obs=after,terminal=done,
                    predicted_next=[y*(1-error)+(1-y)*error for y in after]))
                if done:break
            return records,arena.score()
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);manifest=d/"manifest.json";manifest.write_text(json.dumps(s));ms=sha(manifest)
            parent=None;prior=low;paths=[]
            for i,error in enumerate((1.,.5,0.),1):
                tr,score=word(train,0.);other,other_score=word(assessment,error)
                evidence=replay_word(assessment,other,other_score,2)
                decision=assessment_decision(policy,prior,evidence);prior=decision["chosen"]
                trial=dict(parameter="core.C.values",accepted=False,trials=[dict(label="axis0+",changed=True)],
                    baseline_source_calls=1,trial_source_calls=1,full_source_replay=False,full_source_calls=2,
                    trial_suffix_blocks=0,joint_objective=True,target_tokens=len(tr),backward_calls=0,
                    objective_before=5.,objective_after=5.)
                selection=dict(before=dict(loss=2.,target_tokens=len(other)),candidates=[
                    dict(objective=p,trial=trial,eligibility=None,outer=None) for p in cs],
                    proposed_index=None,selected_index=None,replay=None,accepted=False,outer_calls=1,
                    current_semantic_authority=False,outer_criterion_revised=False)
                ep=dict(**score,trajectory=tr,assessment_trajectory=other,assessment_score=other_score,
                    assessment_rechart=decision,assessment_objective=prior,assessment_index=1,
                    selection=selection,trace_retained_after_revision=False,parameter="core.C.values",core_updated=False)
                path=d/f"episode_{i:06d}.pt"
                torch.save(dict(schema="x369.connectome-resident.v1",manifest_sha=ms,revision=i,index=0,
                    parent_sha=parent,learning="forward",control="source",accepted_updates=0,
                    source_calibration_scope="initialization_only",current_source_fidelity_certified=False,
                    optimizer=None,episode=ep,resource=dict(episode_seconds=1.,peak_allocated=8,peak_reserved=16)),path)
                parent=sha(path);paths.append(path)
            result=audit(manifest,ms,d)
            self.assertTrue(result["complete"])
            self.assertEqual([q["assessment_rechart"]["chosen"] for q in result["records"]],[high,high,low])
            self.assertEqual(result["current_assessment"],low)
            self.assertEqual(result["accepted_updates"],0)
            self.assertEqual(result["forward_source_cost"]["full_objective_calls"],15)
            cp=torch.load(paths[-1],weights_only=True)
            for field in ("prior","chosen","evidence","core_updated","target"):
                altered=copy.deepcopy(cp);ep=altered["episode"]
                if field=="prior":ep["assessment_rechart"]["prior"]=low
                elif field=="chosen":ep["assessment_rechart"]["chosen"]=high
                elif field=="evidence":ep["assessment_rechart"]["evidence"]["brier"]=1.
                elif field=="core_updated":ep["core_updated"]=True
                else:ep["assessment_trajectory"][0]["next_obs"]=(9,)*13
                torch.save(altered,paths[-1])
                with self.assertRaises(ValueError):audit(manifest,ms,d)
                torch.save(cp,paths[-1])
