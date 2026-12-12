"""CPU source contracts; native gfx803 timing and acceptance separate."""
import itertools,unittest,dataclasses,tempfile
from pathlib import Path
import torch
from models.x369_binary_hyperfabric import (walsh16,outer_shift,face_vertices,
    face_split,face_reopen,face_children,face_translate,coarse_fine,
    reopen_coarse_fine,hyper_chart,hyper_reopen,degree_energy,edge_energy,
    mixed_action,complete,completed_action,invariant_features,e8_features)
from models.x369_completed_torus_e8 import reopen_native_completed
from models.model import LeechConfig,LeechGPT

class BinaryHyperfabric(unittest.TestCase):
    def setUp(self):
        self.x=torch.randn(2,384,generator=torch.Generator().manual_seed(369),dtype=torch.float64)

    def test_faces_and_residuals(self):
        counts=[0]*5;refinements=0;translations=0
        for face in itertools.product((-1,0,1),repeat=4):
            v=set(face_vertices(face));d=face.count(0);counts[d]+=1
            self.assertEqual(len(v),2**d)
            self.assertTrue(torch.equal(face_reopen(*face_split(self.x,face),face),self.x))
            for k in range(4):
                if face[k]:continue
                a,b=map(lambda f:set(face_vertices(f)),face_children(face,k))
                self.assertEqual(a|b,v);self.assertFalse(a&b);refinements+=1
            for m in range(16):
                self.assertEqual({i^m for i in v},set(face_vertices(face_translate(face,m))))
                translations+=1
        self.assertEqual(counts,[16,32,24,8,1])
        self.assertEqual((refinements,translations),(108,1296))
        for k in range(4):
            torch.testing.assert_close(reopen_coarse_fine(*coarse_fine(self.x,k),k),
                self.x,rtol=1e-12,atol=1e-12)

    def test_walsh_and_full_metric(self):
        H=torch.tensor([[(-1)**((i&j).bit_count()) for j in range(16)] for i in range(16)],dtype=torch.float64)
        self.assertTrue(torch.equal(H@H,16*torch.eye(16,dtype=H.dtype)))
        z=self.x.reshape(2,16,24);w=walsh16(z)
        torch.testing.assert_close(w,H@z/4,atol=1e-12,rtol=1e-12)
        for m in range(16):
            t=walsh16(outer_shift(self.x,m).reshape(z.shape))
            torch.testing.assert_close(t,w*H[:,m,None],atol=1e-12,rtol=1e-12)
        q=hyper_chart(self.x)
        torch.testing.assert_close(hyper_reopen(q),self.x,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(q.norm(),self.x.norm(),atol=1e-12,rtol=1e-12)
        self.assertAlmostEqual(float(edge_energy(self.x)),sum(2*k*e for k,e in enumerate(degree_energy(q))),places=8)

    def test_full_completion_and_consumer(self):
        x=self.x[:1];h=self.x[1:]
        mu=torch.randn(1,16,3,1,dtype=x.dtype)
        full=complete(x,mu);xx,mm=reopen_native_completed(full)
        torch.testing.assert_close(xx,x,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(mm,mu,atol=1e-12,rtol=1e-12)
        for b,s,t,u in itertools.product(range(16),range(3),range(3),range(3)):
            z=mixed_action(x,b,s,(t,u))
            means=mu[...,[i^b for i in range(16)],:,:].roll(-s,dims=-2)
            torch.testing.assert_close(complete(z,means),completed_action(full,b,s,(t,u)),
                atol=1e-11,rtol=1e-11)
        for b,t,u in [(1,1,0),(7,0,2),(15,2,1)]:
            a=mixed_action(x,b,0,(t,u));c=mixed_action(h,b,0,(t,u))
            torch.testing.assert_close(invariant_features(a,c),invariant_features(x,h),atol=1e-10,rtol=1e-10)
            torch.testing.assert_close(e8_features(a,c),e8_features(x,h),atol=1e-10,rtol=1e-10)

    def test_legacy_and_actual_zero_transplant(self):
        from scripts.x369_p0_active import load_model
        from scripts.x369_hyperfabric_learning import transplant_hyperfabric,hyperfabric_step
        from scripts.x369_geometric_learning import task
        cfg=LeechConfig(vocab_size=16,d_model=384,n_layers=1,n_heads=8,block_size=8,
            dropout=0.,lambda_geo=.01,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_even_width=12,moe_guarded_ffn=True,moe_deployed_parity=True,
            moe_route_geometry="c2_c3_residual")
        source=LeechGPT(cfg).eval()
        with tempfile.TemporaryDirectory() as td:
            cp=Path(td)/"legacy.pt";old=dataclasses.asdict(cfg);del old["moe_hyperfabric_residual"]
            torch.save(dict(config=old,model_state_dict=source.state_dict()),cp)
            source=load_model(cp)
            self.assertIsNone(source.cfg.moe_hyperfabric_residual)
        ids=torch.tensor([[1,2,3,4]])
        for kind in ("pair","e8"):
            m,q=transplant_hyperfabric(source,kind,ids,"cpu")
            self.assertTrue(q["ar_block_logits_hidden_history_bitwise"])
            old=m.blocks[-1].moe.c3_residual_weight.clone()
            receipt=hyperfabric_step(m,task(ids,"block",2,41,2),3e-5,.001)
            self.assertEqual(receipt["backward_calls"],0)
            self.assertLessEqual(receipt["objective_after"],receipt["objective_before"])
            self.assertTrue(torch.equal(old,m.blocks[-1].moe.c3_residual_weight))
            self.assertFalse(hasattr(m.blocks[-1].moe,"_retained_hyperfabric_features"))
            if receipt["route_accepted"]:
                self.assertTrue(receipt["full_source_replay"])
                self.assertGreater(receipt["route_parameter_delta_norm"],0)
            with tempfile.TemporaryDirectory() as td:
                cp=Path(td)/"new.pt"
                torch.save(dict(config=dataclasses.asdict(m.cfg),model_state_dict=m.state_dict()),cp)
                new=load_model(cp)
                self.assertEqual(new.cfg.moe_hyperfabric_residual,kind)
                self.assertTrue(torch.equal(new.blocks[-1].moe.hyperfabric_weight,m.blocks[-1].moe.hyperfabric_weight))

    def test_recursive_binary_fibres(self):
        from models.x369_binary_hyperfabric import binary_fibre_transform
        for depth in range(1,7):
            x=torch.arange(2**depth,dtype=torch.float64).reshape((2,)*depth)
            axes=tuple(range(depth))
            a=binary_fibre_transform(x,axes,normalization="average")
            self.assertTrue(torch.equal(binary_fibre_transform(a,axes,normalization="average",inverse=True),x))
            q=binary_fibre_transform(x,axes)
            torch.testing.assert_close(binary_fibre_transform(q,axes,inverse=True),x,atol=1e-12,rtol=1e-12)
            torch.testing.assert_close(q.norm(),x.norm(),atol=1e-12,rtol=1e-12)
        x=self.x.reshape(2,16,24)
        for axis in (0,1,2):
            y=x.movedim(1,axis)
            z=y.movedim(axis,-1);shape=z.shape
            for bit in range(4):
                stride=1<<bit
                a,b=z.reshape(*shape[:-1],16//(2*stride),2,stride).unbind(-2)
                z=torch.stack((a+b,a-b),dim=-2).reshape(shape)
            self.assertTrue(torch.equal(walsh16(y,axis),(z*.25).movedim(-1,axis)))


    def test_hyperfabric_suffix_schedule_and_replay(self):
        from scripts.x369_hyperfabric_learning import hyperfabric_layer_at,hyperfabric_suffix_step
        from scripts.x369_geometric_learning import task,forward
        self.assertEqual([hyperfabric_layer_at(i,1) for i in (1,3,11)],[None,0,0])
        self.assertEqual([hyperfabric_layer_at(i,3) for i in (3,11,19,27)],[2,1,0,2])
        cfg=LeechConfig(vocab_size=16,d_model=384,n_layers=2,n_heads=8,block_size=8,
            dropout=0.,lambda_geo=.01,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_even_width=12,moe_guarded_ffn=True,moe_deployed_parity=True,
            moe_route_geometry="c2_c3_residual",moe_hyperfabric_residual="pair")
        m=LeechGPT(cfg).eval();ids=torch.tensor([[1,2,3,4]])
        for kind,visit in (("ar",0),("block",1)):
            pr=task(ids,kind,2,41,2);old={k:v.clone() for k,v in m.state_dict().items()}
            q=hyperfabric_suffix_step(m,pr,0,visit,.001)
            self.assertEqual(q["backward_calls"],0)
            self.assertLessEqual(q["objective_after"],q["objective_before"])
            self.assertEqual(q["objective_after"],float(forward(m,pr)[0]))
            self.assertFalse(q["orientation_discarded"])
            self.assertNotIn("select_source_experts",m.blocks[0].moe.__dict__)
            for k,v in m.state_dict().items():
                if k!="blocks.0.moe.hyperfabric_weight" or not q["route_accepted"]:
                    self.assertTrue(torch.equal(old[k],v),k)
            if q["route_accepted"]:self.assertTrue(q["full_source_replay"])


    def test_e8_oriented_root_observation(self):
        from models.x369_binary_hyperfabric import (e8_fixed_activation_separator,
            e8_spatial_reflection,e8_orientation_receipt,conjugate_spatial_chart)
        x=self.x[:,None,:].expand(2,2,384).clone()
        h=x.clone();h[:,1]=-h[:,1]
        torch.testing.assert_close(e8_spatial_reflection(h),conjugate_spatial_chart(h),atol=1e-10,rtol=1e-10)
        q=e8_orientation_receipt(x,h,torch.ones(1,384,dtype=x.dtype))
        self.assertLess(q["diagonal_feature_error_max"],1e-10)
        w=e8_fixed_activation_separator(self.x)
        self.assertLess(w["initial_error"],1e-10)
        self.assertGreater(w["fixed_probe_change"],1.)

    def test_endpoint_replay(self):
        from scripts.x369_hyperfabric_learning import endpoint_step
        from scripts.x369_geometric_learning import task,forward
        cfg=LeechConfig(vocab_size=16,d_model=384,n_layers=1,n_heads=8,block_size=8,
            dropout=0.,lambda_geo=.01,moe_experts=2,moe_top_k=2,moe_expert_width=12,
            moe_even_width=12,moe_guarded_ffn=True,moe_deployed_parity=True,
            moe_route_geometry="c2_c3_residual",moe_hyperfabric_residual="pair")
        m=LeechGPT(cfg).eval();pr=task(torch.tensor([[1,2,3,4]]),"block",2,41,2)
        for k in range(4):
            old={n:v.clone() for n,v in m.state_dict().items()}
            q=endpoint_step(m,pr,k,.001)
            self.assertEqual(q["backward_calls"],0)
            self.assertLessEqual(q["objective_after"],q["objective_before"])
            self.assertEqual(q["objective_after"],float(forward(m,pr)[0]))
            for n,v in m.state_dict().items():
                if n!=q["parameter"] or not q["endpoint_accepted"]:self.assertTrue(torch.equal(old[n],v),n)


    def test_indexed_actual_face_stalks(self):
        from models.x369_binary_hyperfabric import NativeFace,restrict_native_stalks,reopen_native_stalks
        from models.x369_signed_fibre import encode
        x=self.x.clone();index=("model-revision","history-revision",3,1)
        for axes in itertools.product((-1,0,1),repeat=4):
            q=restrict_native_stalks(x,NativeFace(axes),index)
            self.assertEqual(len(q.incident),2**axes.count(0))
            self.assertNotIn(encode((0,0,0,0)),q.incident)
            self.assertTrue(torch.equal(reopen_native_stalks(q,index),x))
            with self.assertRaises(ValueError):reopen_native_stalks(q,index+("other",))


    def test_fully_masked_endpoint_refusal(self):
        from scripts.x369_hyperfabric_learning import endpoint_step
        from tests.test_x369_geometric_p0 import fixture
        from scripts.x369_geometric_learning import task
        m=fixture();pr=task(torch.tensor([[1,2,3,4]]),"block",0,41,1)
        self.assertTrue(bool(pr[3].all()))
        q=endpoint_step(m,pr,0,.001)
        self.assertEqual(q["reason"],"all_input_embeddings_masked")
        self.assertFalse(q["endpoint_accepted"])


    def test_face_cover_gluing_and_refusal(self):
        from dataclasses import replace
        from models.x369_binary_hyperfabric import NativeFace,restrict_native_stalks,glue_native_face_cover
        x=self.x.clone();x[...,0]=0.;idx=("model","history",3,1)
        faces=[NativeFace(f) for f in ((-1,0,0,0),(1,0,0,0),(0,-1,0,0))]
        rs=[restrict_native_stalks(x,f,idx) for f in faces]
        z,q=glue_native_face_cover(rs,idx)
        self.assertTrue(torch.equal(z,x))
        self.assertEqual(q["covered_corners"],16);self.assertEqual(q["exact_overlap_checks"],8)
        with self.assertRaises(ValueError):glue_native_face_cover(rs[:1],idx)
        with self.assertRaises(ValueError):glue_native_face_cover(rs,idx+("stale",))
        changed=dict(rs[2].incident);k=next(iter(changed));changed[k]=changed[k].clone()
        changed[k][...,0]+=1.
        with self.assertRaises(ValueError):glue_native_face_cover(rs[:2]+[replace(rs[2],incident=changed)],idx)
