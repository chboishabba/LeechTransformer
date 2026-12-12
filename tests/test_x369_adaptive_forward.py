import unittest
import torch
from models.model import LeechConfig,LeechGPT
from scripts.x369_adaptive_forward import adaptive_step,adaptive_parameter,signed_basis
from scripts.x369_geometric_learning import task,forward

class AdaptiveForward(unittest.TestCase):
    def test_signed_plane_and_native_complement(self):
        p=torch.zeros(1,4,dtype=torch.float64)
        D=torch.tensor([[0.,1.,-1.,0.],[0.,-1.,1.,0.]],dtype=p.dtype)
        b,k=signed_basis(p,D,0)
        self.assertEqual(k,["native","signed_relative"])
        U=torch.stack([v.flatten() for v in b])
        torch.testing.assert_close(U@U.T,torch.eye(2,dtype=p.dtype))
        self.assertLess(float(b[1][0,2]),0.)

    def test_actual_replay_and_family_cycle(self):
        cfg=LeechConfig(vocab_size=16,d_model=384,n_layers=2,n_heads=8,block_size=8,
            dropout=0.,lambda_geo=.01,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_even_width=12,moe_guarded_ffn=True,moe_deployed_parity=True,
            moe_route_geometry="c2_c3_residual",moe_hyperfabric_residual="pair")
        m=LeechGPT(cfg).eval()
        arms=[n for n,p in m.named_parameters() if p.requires_grad and p.numel()]
        self.assertEqual([adaptive_parameter(m,k)[0] for k in range(len(arms))],arms)
        self.assertTrue(all(adaptive_parameter(m,k+len(arms))[2]==1 for k in range(len(arms))))
        for objective,layer in (("ar",0),("block",None)):
            pr=task(torch.tensor([[1,2,3,4]]),objective,2,41,2)
            old={n:v.clone() for n,v in m.state_dict().items()}
            if layer is not None:
                from scripts.x369_adaptive_forward import capture_baseline
                from scripts.x369_geometric_learning import prefix_state,suffix
                base,h,D=capture_baseline(m,pr,layer,m.blocks[layer].moe)
                self.assertTrue(torch.equal(h,prefix_state(m,pr,layer)))
                actual=suffix(m,pr,layer,h)
                self.assertEqual(base[2],actual[2])
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(base[:2],actual[:2])))
                self.assertGreater(D.shape[0],0)
            q=adaptive_step(m,pr,0,.001,layer,coupled=layer is not None)
            self.assertEqual(q["baseline_source_calls"],1)
            self.assertEqual(q["baseline_prefix_recomputations"],0)
            self.assertEqual(q["baseline_suffix_recomputations"],0)
            self.assertLessEqual(q["objective_after"],q["objective_before"])
            self.assertEqual(q["objective_after"],float(forward(m,pr)[0]))
            self.assertEqual(q["backward_calls"],0)
            if layer is None:self.assertLessEqual(len(q["trials"]),8)
            else:
                d=q["subspace_dimension"]
                self.assertLessEqual(len(q["trials"]),2*d+4+2*d*(d-1)+2)
                if d>1:self.assertEqual(q["coupled_secant"]["mixed_pairs"],d*(d-1)//2)
            for n,v in m.state_dict().items():
                if n!=q["parameter"] or not q["accepted"]:self.assertTrue(torch.equal(old[n],v),n)


    def test_absolute_family_and_layer_slots_disjoint(self):
        from scripts.x369_adaptive_forward import adaptive_family_visit
        from scripts.x369_adaptive_forward import adaptive_layer_at
        for L in range(1,65):
            p=8
            for k in range(3*L):
                self.assertIsNone(adaptive_family_visit(3+k*p,L))
                self.assertEqual(adaptive_family_visit(7+k*p,L),k)
                self.assertIsNone(adaptive_layer_at(7+k*p,L))
                self.assertEqual(adaptive_layer_at(3+k*p,L),L-1-k%L)


    def test_unified_objectives_do_not_skip_family_indices(self):
        from scripts.x369_adaptive_forward import unified_family_slot
        for paired in (False,True):
            for stream in (False,True):
                modes=["ordinary"]+(["paired"] if paired else [])+(["stream"] if stream else [])
                for visit in range(64):
                    self.assertEqual(unified_family_slot(visit,paired,stream),(modes[visit%len(modes)],visit//len(modes)))


class CollectiveForward(unittest.TestCase):
    def test_all_orientations_and_source_cost(self):
        import itertools
        from scripts.x369_adaptive_forward import collective_corners

        class Source(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w=torch.nn.Parameter(torch.zeros(3,dtype=torch.float64))

        rows=torch.eye(3,dtype=torch.float64)[1:]
        for target in itertools.product((-1,1),repeat=3):
            model=Source().eval()
            calls=[]
            def objective():
                calls.append(model.w.detach().clone())
                sign=tuple(int(v.sign()) for v in model.w)
                loss=10 if not any(sign) else 6 if sign==target else 12
                q=model.w.new_tensor(loss)
                return q,q,1,dict(source="controlled collective landscape")
            old=model.w.detach().clone()
            base=adaptive_step(model,None,0,1.,objective=objective,proposal_rows=rows)
            self.assertFalse(base["accepted"])
            self.assertTrue(torch.equal(model.w,old))
            self.assertEqual(len(calls),base["full_source_calls"])
            calls.clear()
            result=adaptive_step(model,None,0,1.,objective=objective,
                                 proposal_rows=rows,collective=True)
            self.assertTrue(result["accepted"])
            self.assertEqual(result["objective_after"],6.)
            self.assertEqual(tuple(int(v.sign()) for v in model.w),target)
            self.assertAlmostEqual(float(model.w.norm()),1.)
            self.assertEqual(result["collective_probe"]["evaluated"],8)
            self.assertEqual(len(calls),result["full_source_calls"])
            self.assertEqual(result["trial_source_calls"],base["trial_source_calls"]+8)
            self.assertTrue(result["full_source_replay"])
            self.assertEqual(len(list(collective_corners(old,[rows[0]],1.))),0)

    def test_collective_replay_failure_restores_parameter(self):
        model=torch.nn.Linear(3,1,bias=False,dtype=torch.float64).eval()
        with torch.no_grad():model.weight.zero_()
        rows=torch.eye(3,dtype=torch.float64)[1:]
        seen=set()
        def objective():
            sign=tuple(int(v.sign()) for v in model.weight.flatten())
            winning=sign==(1,1,1)
            loss=10 if not any(sign) else 6 if winning and sign not in seen else 12
            seen.add(sign)
            q=model.weight.new_tensor(loss)
            return q,q,1,{}
        result=adaptive_step(model,None,0,1.,objective=objective,
                             proposal_rows=rows,collective=True)
        self.assertFalse(result["accepted"])
        self.assertTrue(result["full_source_replay"])
        self.assertEqual(int(torch.count_nonzero(model.weight)),0)


class ResidentCost(unittest.TestCase):
    def test_forward_cost_and_counter_corruption(self):
        from scripts.x369_audit_resident_maze_chain import forward_cost
        from itertools import product
        for rank,enabled,replay,accept,trace,word in product((1,2,3),(False,True),
                (False,True),(False,True),(False,True),(1,7)):
            if accept and not replay:continue
            n=2*rank
            extra=[dict(label='collective:'+''.join(s),changed=True)
                   for s in product('-+',repeat=3)] if enabled and rank==3 else []
            trial=dict(trials=[dict(label=str(i),changed=True) for i in range(n)]+extra,
                baseline_source_calls=1,trial_source_calls=n+len(extra),full_source_replay=replay,
                accepted=accept,full_source_calls=1+n+len(extra)+int(replay),trial_suffix_blocks=0,
                joint_objective=True,target_tokens=word,backward_calls=0,objective_before=10.,
                objective_after=6. if accept else 10.,subspace_dimension=rank)
            if enabled:trial['collective_probe']=dict(dimension=rank,attempted=len(extra),evaluated=len(extra))
            e=dict(trial=trial,trajectory=[None]*word,trace_retained_after_revision=False,
                   eligibility=dict(visits=word) if trace else None)
            self.assertEqual(forward_cost(e,enabled)['objective_observations'],
                             word*(1+n+len(extra)+int(replay)))
            for k,v in [('full_source_calls',0),('target_tokens',word+1),('backward_calls',1)]:
                bad=dict(e,trial=dict(trial,**{k:v}))
                with self.assertRaises(ValueError):forward_cost(bad,enabled)


class ObjectivePhases(unittest.TestCase):
    def test_objective_switch_and_reversal(self):
        from scripts.x369_audit_resident_maze_chain import objective_plan,phase_at,phase_reset
        s=dict(arm="baseline",train_schedule=[0]*6,objective_phases=[
            dict(end=2,arm="baseline",process_weight=0),
            dict(end=4,arm="full_ooda",process_weight=.25),
            dict(end=6,arm="baseline",process_weight=0)])
        p=objective_plan(s)
        self.assertEqual([phase_at(p,i)["arm"] for i in range(1,7)],
                         ["baseline"]*2+["full_ooda"]*2+["baseline"]*2)
        self.assertEqual([i for i in range(1,7) if phase_reset(p,i,"adamw")],[3,5])
        self.assertFalse(any(phase_reset(p,i,"forward") for i in range(1,7)))
        for phases in (s["objective_phases"][:-1],
            [dict(s["objective_phases"][0],end=True)]+s["objective_phases"][1:],
            [dict(s["objective_phases"][0],process_weight=.25)]+s["objective_phases"][1:]):
            with self.assertRaises(ValueError):objective_plan(dict(s,objective_phases=phases))
        sham=objective_plan(dict(s,objective_phases=[dict(end=i,arm="baseline",process_weight=0) for i in (2,4,6)]))
        self.assertFalse(any(p["objective_changed"] for p in sham))
        self.assertEqual([i for i in range(1,7) if phase_reset(sham,i,"adamw")],[3,5])

    def test_historical_evaluation_bound_to_completed_chain(self):
        import json,tempfile,hashlib
        from pathlib import Path
        from scripts.x369_audit_resident_maze_chain import audit
        def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);m=d/"manifest.json"
            s=dict(arm="baseline",learning="adamw",train_schedule=[0,0,0],
                evaluation_schedule=[1,2],mazes=[dict(split="train"),dict(split="dev"),dict(split="heldout")],
                objective_phases=[dict(end=i,arm=arm,process_weight=w) for i,arm,w in
                    [(1,"baseline",0),(2,"full_ooda",.25),(3,"baseline",0)]])
            m.write_text(json.dumps(s));ms=sha(m);parent=None;hashes=[]
            for i,p in enumerate(s["objective_phases"],1):
                cp=d/f"episode_{i:06d}.pt"
                torch.save(dict(schema="x369.connectome-resident.v1",manifest_sha=ms,
                    revision=i,index=0,parent_sha=parent,learning="adamw",control="source",
                    source_calibration_scope="initialization_only",current_source_fidelity_certified=False,
                    accepted_updates=i,optimizer={},objective_phase=dict(p,phase=i-1,start=i,objective_changed=i>1),
                    optimizer_reset=i>1,episode=dict(arm=p["arm"],success=True,steps=1,efficiency=1.),
                    resource=dict(episode_seconds=1.,peak_allocated=8,peak_reserved=16)),cp)
                parent=sha(cp);hashes.append(parent)
            for i,h in enumerate(hashes,1):
                for index in (1,2):
                    (d/f"eval_r{i:06d}_{index:06d}.json").write_text(json.dumps(dict(
                        revision=i,checkpoint_sha=h,final_checkpoint_sha=parent,manifest_sha=ms,
                        index=index,split=s["mazes"][index]["split"],learning=False,donor_assisted=False,
                        control="source",success=True,steps=1,efficiency=1.)))
            out=audit(m,ms,d)
            self.assertTrue(out["complete"] and out["evaluation_complete"])
            self.assertEqual(len(out["objective_phases"]),3)
            self.assertEqual(len(out["evaluations"]),6)
            q=d/"eval_r000001_000002.json";bad=json.loads(q.read_text())
            bad["final_checkpoint_sha"]=hashes[0];q.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):audit(m,ms,d)
