"""CPU comparisons and no-repack immutable initial binding controls."""
import hashlib,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scripts.x369_isolated_forward import compare_reference,save_reference,load_reference
from models.x369_spv_model import ResidentAR,fingerprint

class IsolatedForward(unittest.TestCase):
    def test_original_guard_and_negative_controls(self):
        f=lambda a:np.asarray(a,dtype=np.float32)
        ids=np.array([[[1,0]]],dtype=np.int64);signs=f([[[1,-1]]])
        obs=np.zeros((1,1,8),np.uint32)
        obs[...,:2]=ids;obs[...,2:4]=signs.view(np.uint32)
        obs[...,4:6]=f([[[.3,.7]]]).view(np.uint32)
        ref=dict(logits=f([[[1.,2.]]]),hidden=f([[[3.,4.]]]),ce=f(1.),
            objective=f(1.1),head_credit=f([[1.,2.],[3.,4.]]),targets=np.array(1),
            history_0=f([[[2.,3.]]]),ids_0=ids,signs_0=signs,mixture_0=f([[[.3,.7]]]),
            fixed_objective=f(1.1),fixed_ce=f(1.),fixed_targets=np.array(1),fixed_ids_0=ids,fixed_signs_0=signs)
        native=dict(readout=dict(logits=ref["logits"].copy(),hidden=ref["hidden"].copy(),
            h=ref["history_0"].copy(),o=obs),ce=1.,objective=1.1,targets=1,
            routes=[(ids.copy(),signs.copy())])
        g=torch.from_numpy(ref["head_credit"])
        check=lambda:compare_reference(ref,native,g,[("h","o",2)])
        self.assertTrue(check()["passed"])
        # Explicit v1 observation consumer: same experts and signs, raw
        # slot order differs. Registered/native order remains exact.
        from models.x369_signed_port_observation import SCHEMA,verify
        obs[...,:2]=ids[...,::-1]
        obs[...,2:4]=signs[...,::-1].copy().view(np.uint32)
        obs[...,4:6]=f([[[.7,.3]]]).view(np.uint32)
        native["routes"]=[(ids[...,::-1].copy(),signs[...,::-1].copy())]
        ref["fixed_ids_0"],ref["fixed_signs_0"]=native["routes"][0]
        self.assertFalse(check()["passed"])
        def transported():return compare_reference(ref,native,g,[("h","o",2)],observation_contract=SCHEMA)
        q=transported()
        self.assertTrue(q["passed"]);self.assertFalse(q["raw_ordered_gate_passed"])
        self.assertTrue(verify(q["literal_signed_port_observation"],allow_transport=True,batch=1))
        ref["fixed_ids_0"]=ids
        self.assertFalse(transported()["passed"])
        ref["fixed_ids_0"],ref["fixed_signs_0"]=ids,signs
        obs[...,:2]=ids;obs[...,2:4]=signs.view(np.uint32)
        obs[...,4:6]=f([[[.3,.7]]]).view(np.uint32)
        native["routes"]=[(ids.copy(),signs.copy())]
        obs[...,2:4]=(-signs).view(np.uint32)
        native["routes"]=[(ids.copy(),-signs)]
        self.assertFalse(check()["passed"]);self.assertFalse(check()["signs_exact"])
        obs[...,2:4]=signs.view(np.uint32);native["routes"]=[(ids.copy(),signs.copy())]
        native["readout"]["logits"][0,0,0]+=1
        self.assertIn("logits",check()["failed_numeric_fields"])
    def test_witness_bytes_bound(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"w.npz";r=save_reference(p,{"v":np.arange(3,dtype=np.float32)})
            np.testing.assert_array_equal(load_reference(p,r)["v"],np.arange(3))
            with p.open("ab") as f:f.write(b"x")
            with self.assertRaises(ValueError):load_reference(p,r)
    def test_initial_bind_never_repacks_and_refuses_mutation(self):
        p=torch.nn.Parameter(torch.tensor([1.,-0.]))
        a=ResidentAR.__new__(ResidentAR);a.isolated_forward=True
        a.model=SimpleNamespace(head=SimpleNamespace(weight=p));a.kind="resident_ar_consumer_cut_v2"
        def forbidden():raise AssertionError("unexpected source repack")
        a.banks={"w":((p,),forbidden)};a.bank_layouts={"w":((p,False),)}
        a.initial_banks=SimpleNamespace(initial_values=lambda banks,layouts:{"w":np.frombuffer(p.detach().numpy().tobytes(),np.float32)})
        calls=[]
        def upload(v):
            calls.append(v["w"].tobytes());return {},{"upload_bytes":8}
        a.initial_loader=SimpleNamespace(run=upload);a.segments=[None]
        a.weight_hashes={};a.signatures={};a.bank_bytes={};a.submissions=a.revision_uploads=a.revision_bytes=0
        self.assertEqual(a.bind(),0);self.assertEqual(a.bind(),1)
        self.assertEqual(len(calls),1);self.assertEqual(a.signatures["w"],(fingerprint(p),))
        with torch.no_grad():p.add_(1)
        with self.assertRaisesRegex(ValueError,"immutable"):a.bind()
        self.assertEqual(len(calls),1)
