"""CPU plan/ownership regressions; physical native parity is a separate child."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from models.x369_spv_model import ResidentAR,policy,fingerprint
from scripts.x369_spv_learning import matches
from tests.test_x369_geometric_p0 import fixture

class FakeStream:
    def __init__(self):
        self.slots={};self.allocated=0;self.device_info={}
        self.limits=SimpleNamespace(maxComputeWorkGroupCount=[65535,65535,65535])
        self.initialized=set()
    def buffer(self,n,shape,dtype):
        self.slots[n]=(None,None,tuple(shape),np.dtype(dtype),int(np.prod(shape))*np.dtype(dtype).itemsize)
    def record(self,stages,uploads=(),downloads=()):
        stages=tuple(stages);known=set(uploads);required=set()
        for stage in stages:
            names=[p.name for p in stage.ports]
            assert len(set(names))==len(names)
            for p in stage.ports:
                assert p.name in self.slots
                if p.access in ("r","rw") and p.name not in known:required.add(p.name)
            known.update(p.name for p in stage.ports if p.access in ("w","rw"))
        required.update(n for n in downloads if n not in known)
        def run(inputs=None):
            inputs={} if inputs is None else inputs
            assert set(inputs)==set(uploads)
            assert required<=self.initialized
            self.initialized.update(known)
            return {},dict(upload_bytes=sum(self.slots[n][-1] for n in uploads))
        return SimpleNamespace(run=run,stages=stages,required=required)

class WholeSPV(unittest.TestCase):
    def test_retained_route_fault_report(self):
        from models.x369_spv_model import retained_route_fault_report
        import hashlib
        obs=np.zeros((2,3,8),dtype=np.uint32)
        obs[0,1,:2]=[3,1]
        obs[0,1,6]=0x3f800000
        obs[0,1,7]=16
        obs[1,2,7]=18
        q=retained_route_fault_report(obs,2)
        self.assertEqual(q["failed_sites"],2)
        self.assertEqual(q["flag_counts"],{"16":1,"18":1})
        self.assertEqual(q["samples"][0],dict(row=0,site=1,flags=16,
            original_ids=[3,1],original_gap_bits=0x3f800000))
        self.assertEqual(q["observation_sha256"],hashlib.sha256(obs.tobytes()).hexdigest())
        self.assertEqual(len(retained_route_fault_report(obs,2,limit=1)["samples"]),1)
        with self.assertRaises(ValueError):
            retained_route_fault_report(obs.astype(np.float32),2)

    def test_policy(self):
        p=dict(kind="resident_ar_v1",core_root="/tmp/core",core_head="a"*40,
            device_index=0,allocation_bytes=1024,combined_budget_bytes=2048)
        self.assertEqual(policy(dict(spv_forward=p)),p)
        v2=dict(p,kind="resident_ar_consumer_cut_v2",tile_tokens=16)
        self.assertEqual(policy(dict(spv_forward=v2)),v2)
        with self.assertRaises(ValueError):policy(dict(spv_forward=dict(v2,tile_tokens=0)))
        for bad in (dict(p,allocation_bytes=0),dict(p,core_root="relative"),dict(p,kind="auto")):
            with self.assertRaises(ValueError):policy(dict(spv_forward=bad))

    def test_plan_actual_model_and_live_revisions(self):
        m=fixture().eval()
        a=ResidentAR.__new__(ResidentAR)
        a.model=m;a.B=2;a.T=3;a.N=6;a.D=m.cfg.d_model;a.V=m.cfg.vocab_size;a.H=m.cfg.n_heads
        a.s=FakeStream();a.core=SimpleNamespace(
            Port=lambda n,v:SimpleNamespace(name=n,access=v),
            Stage=lambda shader,ports,groups,push:SimpleNamespace(shader=shader,ports=ports,groups=groups,push=push))
        a.banks={};a.stages=[];a.observations=[];a.signatures={};a.weight_hashes={}
        a.cuts=[];a.bank_phase={};a.tile_tokens=None;a.bank_layouts={};a.bank_bytes={}
        a.revision_uploads=a.revision_bytes=a.submissions=0
        # Only the planner is under test; no CPU model substitution for
        # shader execution. Recurrent ABI pack has separate native parity.
        def pack(t):return t.detach().float().contiguous().numpy().reshape(-1)
        with patch("models.x369_spv_model.cpu_array",pack),patch("models.x369_spv_model.packed_weights",lambda moe:np.ones(7,dtype=np.float32)):
            a.build();a.bind()
            first=a.revision_uploads
            self.assertGreater(first,0)
            self.assertEqual(a.bind(),len(a.segments));self.assertEqual(a.revision_uploads,first)
            with torch.no_grad():m.head.weight.add_(.001)
            earliest=a.bind();self.assertGreater(a.revision_uploads,first)
            from scripts.x369_geometric_learning import shared_readout
            self.assertEqual(earliest,0 if shared_readout(m) else a.bank_phase["head_bank"])
        a.input_program.run({"tokens":np.zeros((2,3),dtype=np.uint32),"targets":np.zeros((2,3),dtype=np.uint32)})
        for program in a.segments:program.run()
        shaders=[s.shader for program in a.segments for s in program.stages]
        self.assertEqual(shaders.count("x369_live_c3_factored"),len(m.blocks))
        self.assertEqual(shaders.count("x369_recurrent_input_pullback"),len(m.blocks))
        self.assertEqual(shaders.count("x369_causal_attention"),len(m.blocks))
        self.assertEqual(shaders[-1],"x369_loss_readout")
        self.assertTrue(a.read_program.required<=a.s.initialized)
        self.assertTrue(all(a.bank_phase[f"l{j}_ports"]==a.bank_phase[f"l{j}_ln1"] for j in range(len(m.blocks))))
        self.assertEqual(len(a.observations),len(m.blocks))

    def test_actual_local_source_consumer(self):
        from scripts.x369_spv_learning import source_observe,source_final_even,relative_credit
        from scripts.x369_geometric_learning import task,route_reweight,final_route_credit
        m=fixture().eval()
        for b in m.blocks:b.moe._fixed_executor="factored_bmm"
        pr=task(torch.tensor([[1,2,3,4],[3,4,5,6]]),"ar",2,41,3)
        ctx={"want_final_affine":True,"want_final_route":True}
        with torch.no_grad():
            source,routes=source_observe(m,pr,retained=ctx)
            p=m.blocks[-1].even_student[-1].weight
            before=p.clone()
            try:
                p[0,0].add_(.001)
                local,lr=source_final_even(m,pr,ctx,p)
                actual,ar=source_observe(m,pr)
                self.assertEqual(local[2],actual[2])
                for x,y in zip(local[:2],actual[:2]):self.assertTrue(torch.equal(x,y))
                for (a,b),(c,d) in zip(lr,ar):
                    np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
            finally:p.copy_(before)
            route=route_reweight(m,pr,ctx["route_context"])
            for x,y in zip(source[:2],route[2:4]):self.assertTrue(torch.equal(x,y))
            old=final_route_credit(m,pr,ctx["route_context"][0],include_resonance=True)[0,m.cfg.d_model:]
            g,D,w=relative_credit(m,pr,ctx["route_context"][0])
            torch.testing.assert_close(g,old,atol=1e-6,rtol=1e-4)
            self.assertEqual(D.shape,(6,m.cfg.d_model));self.assertEqual(w.shape,(6,))

    def test_v2_local_cut_plan(self):
        m=fixture().eval()
        a=ResidentAR.__new__(ResidentAR)
        a.model=m;a.B=2;a.T=3;a.N=6;a.D=m.cfg.d_model;a.V=m.cfg.vocab_size;a.H=m.cfg.n_heads
        a.kind="resident_ar_consumer_cut_v2";a.tile_tokens=2;a.port_mode="parallel2"
        a.s=FakeStream();a.core=SimpleNamespace(
            Port=lambda n,v:SimpleNamespace(name=n,access=v),
            Stage=lambda shader,ports,groups,push:SimpleNamespace(shader=shader,ports=ports,groups=groups,push=push))
        a.banks={};a.stages=[];a.observations=[];a.signatures={};a.weight_hashes={}
        a.cuts=[];a.bank_phase={};a.bank_layouts={};a.bank_bytes={}
        a.revision_uploads=a.revision_bytes=a.submissions=0
        def pack(t):return t.detach().float().contiguous().numpy().reshape(-1)
        def packing(moe):return tuple((p,False) for p in moe.parameters())
        def payload(moe):return np.concatenate([pack(p) for p,_ in packing(moe)])
        with patch("models.x369_spv_model.cpu_array",pack),patch("models.x369_spv_model.packed_weights",payload),patch("models.x369_spv_model.packed_layout",packing):
            a.build();a.bind()
        a.input_program.run({"tokens":np.zeros((2,3),dtype=np.uint32),"targets":np.zeros((2,3),dtype=np.uint32)})
        for prog in a.segments:prog.run()
        self.assertTrue(a.route_program.required<=a.s.initialized)
        for j in range(len(m.blocks)):
            self.assertLess(a.bank_phase[f"l{j}_ports"],a.bank_phase[f"l{j}_even0"])
            self.assertLess(a.bank_phase[f"l{j}_even0"],a.bank_phase[f"l{j}_even1"])
            self.assertIn(f"l{j}_expert",a.s.initialized)
        self.assertIn("final_route_history",a.s.initialized)
        self.assertEqual(sum(stage.shader=="x369_live_c3_parallel2" for stage in a.stages),2*len(m.blocks))
        self.assertTrue(all(p.required<=a.s.initialized for p in a.segments[a.route_finish:]))

    def test_literal_coordinate_owner_and_tied_transpose(self):
        import hashlib
        p=torch.nn.Parameter(torch.arange(15,dtype=torch.float32).reshape(3,5))
        tail=torch.tensor([4.,-0.],dtype=torch.float32)
        a=ResidentAR.__new__(ResidentAR)
        a.kind="resident_ar_consumer_cut_v2";a.valid=True;a.pending_cut=None
        a.banks={"head_bank":((p,),None),"embedding":((p,tail),None)}
        a.bank_layouts={"head_bank":((p,True),),"embedding":((p,False),(tail,False))}
        a.bank_phase={"head_bank":3,"embedding":0}
        a.bank_bytes={"head_bank":p.detach().T.contiguous().numpy().reshape(-1).copy(),
            "embedding":np.concatenate((p.detach().numpy().reshape(-1),tail.numpy()))}
        actual={n:v.copy() for n,v in a.bank_bytes.items()}
        a.signatures={n:tuple(fingerprint(t) for t in ts) for n,(ts,_) in a.banks.items()}
        a.weight_hashes={n:hashlib.sha256(v.tobytes()).hexdigest() for n,v in actual.items()}
        a.patch_programs={};a.coordinate_patches=a.submissions=a.revision_uploads=a.revision_bytes=0
        a.wall_seconds=a.max_submit_seconds=0.
        a.check_budget=lambda:None
        a.core=SimpleNamespace(Port=lambda n,v:SimpleNamespace(name=n,access=v),
            Stage=lambda shader,ports,groups,push:SimpleNamespace(ports=ports))
        def record(stages,uploads):
            name=stages[0].ports[1].name
            def run(values):
                j,word=values["coordinate_patch"]
                actual[name].view(np.uint32)[j]=word
                return {},dict(upload_bytes=8,submit_to_fence_seconds=0.)
            return SimpleNamespace(run=run)
        a.s=SimpleNamespace(record=record)
        with torch.no_grad():p.view(-1)[7].copy_(torch.tensor(-0.))
        self.assertTrue(a.patch_coordinate(p,7))
        self.assertEqual(a.pending_cut,0);self.assertEqual(a.revision_bytes,16)
        self.assertEqual(actual["head_bank"].tobytes(),p.detach().T.contiguous().numpy().tobytes())
        self.assertEqual(actual["embedding"].tobytes(),np.concatenate((p.detach().numpy().reshape(-1),tail.numpy())).tobytes())
        a.pending_cut=None
        with torch.no_grad():tail[0].add_(1);p.view(-1)[8].add_(1)
        self.assertFalse(a.patch_coordinate(p,8))
        self.assertEqual(a.revision_bytes,16)

    def test_source_route_and_objective_guard(self):
        ids=np.array([[[0,1]]]);sign=np.array([[[1.,-1.]]])
        source=(torch.tensor(2.),torch.tensor(1.9),1)
        native=dict(objective=2.,ce=1.9,targets=1,routes=[(ids.copy(),sign.copy())])
        self.assertTrue(matches(source,[(ids,sign)],native))
        self.assertFalse(matches(source,[(ids,sign)],dict(native,objective=2.1)))
        self.assertFalse(matches(source,[(ids,sign)],dict(native,routes=[(ids[...,::-1],sign)])))
        self.assertFalse(matches(source,[(ids,sign)],dict(native,routes=[(ids,-sign)])))
        from scripts.x369_spv_learning import mismatch_details,require_baseline
        wrong=dict(native,routes=[(ids[...,::-1],-sign)],route_gaps=[np.array([[1.e-7]],dtype=np.float32)])
        detail=mismatch_details(source,[(ids,sign)],wrong)["layers"][0]
        self.assertEqual((detail["layer"],detail["first_row"],detail["first_site"]),(0,0,0))
        self.assertEqual((detail["route_sites"],detail["sign_sites"]),(1,1))
        self.assertEqual(detail["source_ids"],[0,1]);self.assertEqual(detail["native_ids"],[1,0])
        self.assertAlmostEqual(detail["native_score_gap"],1.e-7)
        with self.assertRaisesRegex(ValueError,"native_score_gap"):require_baseline(source,[(ids,sign)],wrong)
        require_baseline(source,[(ids,sign)],native)


if __name__=="__main__":unittest.main()

class SignedPortObservation(unittest.TestCase):
    def test_witness_and_parent_replay(self):
        from models.x369_signed_port_observation import layer,receipt,verify
        a=np.array([[[0,3],[1,2]]]);s=np.array([[[-1,1],[1,-1]]],np.float32)
        w=np.array([[[.5,.5],[.25,.75]]],np.float32)
        b=a.copy();b[0,0]=b[0,0,::-1]
        t=s.copy();t[0,0]=t[0,0,::-1]
        v=w.copy();v[0,0]=[.5000001,.4999999]
        aligned,q=layer(a,s,w,b,t,v,allow_transport=True)
        self.assertFalse(q["raw_ids_exact"]);self.assertFalse(q["raw_signs_exact"])
        self.assertEqual(q["nonidentity_sites"],1)
        self.assertTrue(np.array_equal(aligned[0,0],v[0,0,::-1]))
        r=receipt([q],[(b,t)],allow_transport=True)
        self.assertFalse(r["raw_ordered_gate_passed"])
        self.assertTrue(verify(r,allow_transport=True,batch=1))
        from copy import deepcopy
        from models.x369_signed_port_observation import encode
        changed=deepcopy(r);changed["registered"][0]["ids"]=encode(a,"<i8")
        with self.assertRaises(ValueError):verify(changed,allow_transport=True,batch=1)
        with self.assertRaises(ValueError):receipt([q],[(a,s)],allow_transport=True)
        with self.assertRaises(ValueError):verify(r,allow_transport=False,batch=1)
        with self.assertRaises(ValueError):verify(r,allow_transport=True,batch=2)
        q["forward"]=q["inverse"].copy();q["forward"]["sha256"]="0"*64
        with self.assertRaises(ValueError):verify(r,allow_transport=True,batch=1)

    def test_negative_controls(self):
        from models.x369_signed_port_observation import layer
        a=np.array([[[0,3]]]);s=np.array([[[-1,1]]],np.float32)
        w=np.array([[[.5,.5]]],np.float32)
        b=a[...,::-1];t=s[...,::-1]
        for args,allowed in [
            ((a,s,w,b,t,w),False),
            ((a,s,w,b,s,w),True),
            ((a,s,w,np.array([[[0,2]]]),s,w),True),
            ((a,s,w,b,t,np.array([[[.9,.1]]],np.float32)),True),
            ((a,s,w,b,t,np.array([[[np.nan,.5]]],np.float32)),True),
            ((a*0,s,w,a*0,s,w),True)]:
            with self.assertRaises(ValueError):layer(*args,allow_transport=allowed)
        aligned,q=layer(a,s,w,a,s,w,allow_transport=False)
        self.assertTrue(q["raw_ids_exact"] and q["raw_signs_exact"])
        self.assertTrue(np.array_equal(aligned,w))
