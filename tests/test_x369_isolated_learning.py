"""CPU protocol controls. Mock stream is NOT physical qualification."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from models.x369_spv_model import fingerprint,mirror_array,cpu_array
from scripts.x369_isolated_learning import NativeOwner,named,sha,tensor_bytes
from scripts.x369_source_acceptance import model_digest

class Backend:
    def __init__(self):
        self.model=torch.nn.Module();self.model.head=torch.nn.Linear(2,1,bias=False)
        with torch.no_grad():self.model.head.weight.copy_(torch.tensor([[1.,2.]]))
        self.model.eval();self.p=self.model.head.weight
        self.isolated_forward=True;self.setup_only=False;self._peer_hip_reserved=1
        self.kind="resident_ar_consumer_cut_v2";self.s=SimpleNamespace(poisoned=False,closed=False,submission_state="retired")
        self.banks={"head_bank":((self.p,),None)}
        self.bank_layouts={"head_bank":((self.p,True),)}
        self.weight_hashes={};self.signatures={};self.valid=True;self.pending_cut=None
        self.initial_banks=SimpleNamespace(receipt=dict(model_sha256=model_digest(self.model),bank_hashes=self.hashes()))
        self.calls=0
    def hashes(self):return {"head_bank":sha(tensor_bytes(self.p))}
    def check_budget(self):pass
    def bind(self):
        self.weight_hashes=self.hashes();self.signatures={"head_bank":(fingerprint(self.p),)}
    def run(self,pr,**kwargs):
        self.bind();self.calls+=1
        v=2. if tensor_bytes(self.p)==np.array([[1.,2.]],np.float32).tobytes() else 1.
        return dict(objective=v,ce=v,targets=2,routes=routes(),readout={"actual":self.p.detach().numpy().copy()})
    def patch_coordinate(self,p,index):self.bind();return True
    def receipt(self):return {"calls":self.calls}

def routes():return [(np.array([[[0,1],[0,1]]]),np.ones((1,2,2),np.float32))]
def tokens():return [np.array([[1,2]],np.int64),np.array([[2,3]],np.int64)]

class IsolatedLearning(unittest.TestCase):
    def fixture(self,preflight=False):
        b=Backend();o=NativeOwner(b,"a"*64,9,preflight=preflight)
        def call(op,**args):
            return o.exchange(dict(session="a"*64,seq=o.seq+1,hip_reserved=1,op=op,args=args))["value"]
        call("hello",seal=b.initial_banks.receipt,topology=named(b.model,"cpu")[2])
        call("begin",step=9,source=(2.,2.,2),routes=routes())
        call("run",tokens=tokens(),route=None,full=False,force=False)
        return b,o,call
    def test_coordinate_commit_and_rejected_step_restore(self):
        b,o,call=self.fixture();raw=np.array([[.5,2.]],np.float32).tobytes()
        self.assertTrue(call("patch",name="head.weight",index=0,word=int.from_bytes(raw[:4],"little"),sha256=sha(raw)))
        call("run",tokens=tokens(),route=None,full=False,force=False)
        q=call("finish",accepted=True,source=(1.,1.,2),routes=routes())
        self.assertEqual(q["bank_hashes"],{"head_bank":sha(raw)})
        call("begin",step=10,source=(1.,1.,2),routes=routes())
        call("run",tokens=tokens(),route=None,full=False,force=False)
        candidate=np.array([[.25,2.]],np.float32).tobytes()
        call("replace",name="head.weight",raw=candidate,sha256=sha(candidate))
        call("run",tokens=tokens(),route=None,full=False,force=False)
        call("replace",name="head.weight",raw=raw,sha256=sha(raw))
        q=call("finish",accepted=False,source=None,routes=None)
        self.assertEqual(q["bank_hashes"],{"head_bank":sha(raw)})
        self.assertFalse(b.valid)
    def test_wrong_word_poison_and_no_following_work(self):
        b,o,call=self.fixture()
        wrong=np.array([[.5,3.]],np.float32).tobytes()
        with self.assertRaisesRegex(ValueError,"single word"):
            call("patch",name="head.weight",index=0,word=int.from_bytes(wrong[:4],"little"),sha256=sha(wrong))
        self.assertTrue(o.poisoned)
        with self.assertRaises(ValueError):call("receipt")
    def test_raw_registered_guard_and_changed_input_refuse(self):
        b,o,call=self.fixture();raw=np.array([[.5,2.]],np.float32).tobytes()
        call("replace",name="head.weight",raw=raw,sha256=sha(raw))
        call("run",tokens=tokens(),route=None,full=False,force=False)
        wrong=[(routes()[0][0][...,::-1].copy(),routes()[0][1])]
        with self.assertRaisesRegex(ValueError,"improving decision"):
            call("finish",accepted=True,source=(1.,1.,2),routes=wrong)
        b,o,call=self.fixture();changed=tokens();changed[0][0,0]=3
        with self.assertRaisesRegex(ValueError,"immutable learning step"):
            call("run",tokens=changed,route=None,full=False,force=False)
    def test_cpu_literal_mirror_does_not_relax_original_pack(self):
        t=torch.tensor([[1.,-0.],[3.,4.]],dtype=torch.float32)
        self.assertEqual(mirror_array(t.T).tobytes(),t.T.contiguous().numpy().tobytes())
        with self.assertRaises(ValueError):cpu_array(t)

    def test_disposable_full_replay_and_shutdown(self):
        b,o,call=self.fixture(preflight=True)
        old=tensor_bytes(b.p);raw=np.array([[.5,2.]],np.float32).tobytes()
        call("replace",name="head.weight",raw=raw,sha256=sha(raw))
        call("run",tokens=tokens(),route=None,full=True,force=False)
        call("replace",name="head.weight",raw=old,sha256=sha(old))
        call("run",tokens=tokens(),route=None,full=True,force=False)
        r=call("finish_preflight",tokens=tokens())
        self.assertTrue(r["restored_bitwise"])
        self.assertEqual(call("shutdown")["bank_hashes"],{"head_bank":sha(old)})
        self.assertTrue(o.shutdown)

    def test_open_transaction_cannot_shutdown(self):
        b,o,call=self.fixture()
        with self.assertRaises(ValueError):call("shutdown")
        self.assertTrue(o.poisoned)

    def test_preflight_nonrestored_source_refused(self):
        b,o,call=self.fixture(preflight=True)
        raw=np.array([[.5,2.]],np.float32).tobytes()
        call("replace",name="head.weight",raw=raw,sha256=sha(raw))
        call("run",tokens=tokens(),route=None,full=True,force=False)
        with self.assertRaises(ValueError):call("finish_preflight",tokens=tokens())
        self.assertTrue(o.poisoned)

    def test_baseline_evidence_distinguishes_order_sign_and_banks(self):
        from scripts.x369_isolated_learning import baseline_refusal_evidence
        from scripts.x369_spv_learning import matches
        a=np.array([[[0,1],[2,3]]])
        b=np.array([[[1.,-1.],[1.,1.]]],np.float32)
        source=(2.,2.,2);rs=[(a,b)]
        native=dict(objective=2.,ce=2.,targets=2,routes=[(a[...,::-1],b[...,::-1])],
            route_gaps=[np.array([[.001,.002]],np.float32)])
        row=baseline_refusal_evidence(source,rs,native,{"bank":"old"},{"bank":"old"})
        self.assertFalse(matches(source,rs,native))
        self.assertTrue(row["bank_hashes_exact"])
        self.assertEqual(row["layers"][0]["id_mismatch_sites"],2)
        self.assertEqual(row["layers"][0]["sorted_signed_equal_sites"],2)
        self.assertEqual(row["layers"][0]["first_mismatch"]["site"],[0,0])
        native["routes"]=[(a,b.copy())];native["routes"][0][1][0,0,0]=-1
        row=baseline_refusal_evidence(source,rs,native,{"bank":"old"},{"bank":"new"})
        self.assertFalse(row["bank_hashes_exact"])
        self.assertEqual(row["bank_differences"],[dict(bank="bank",expected="old",actual="new")])
        self.assertEqual(row["layers"][0]["sorted_signed_equal_sites"],1)
        native["objective"]=3.;native["targets"]=3
        row=baseline_refusal_evidence(source,rs,native,{}, {})
        self.assertFalse(row["objective"]["exact_guard"]);self.assertFalse(row["targets"]["exact"])
        self.assertFalse(baseline_refusal_evidence(source,rs,None,{}, {})["native_result_present"])

    def test_baseline_refusal_still_poisoned_and_not_retried(self):
        from unittest.mock import patch
        b=Backend();o=NativeOwner(b,"a"*64,9)
        def call(op,**args):
            return o.exchange(dict(session="a"*64,seq=o.seq+1,hip_reserved=1,op=op,args=args))["value"]
        call("hello",seal=b.initial_banks.receipt,topology=named(b.model,"cpu")[2])
        call("begin",step=9,source=(3.,2.,2),routes=routes())
        with patch("scripts.x369_stage_trace.mark") as mark:
            with self.assertRaisesRegex(ValueError,"exact registered baseline and committed banks"):
                call("run",tokens=tokens(),route=None,full=False,force=False)
            self.assertEqual(mark.call_args.args,("isolated.baseline_refusal","observed"))
            self.assertFalse(mark.call_args.kwargs["objective"]["exact_guard"])
        self.assertTrue(o.poisoned);self.assertEqual(b.calls,1)
        with self.assertRaises(ValueError):call("run",tokens=tokens(),route=None,full=False,force=False)
        self.assertEqual(b.calls,1)

    def test_baseline_witness_cpu_mirror_and_literal_banks(self):
        from scripts.x369_isolated_learning import baseline_witness
        from scripts.x369_resume_parity import exact_tree
        import tempfile
        from pathlib import Path
        b=Backend();seen=[];o=NativeOwner(b,"a"*64,9,evidence_sink=seen.append)
        def call(op,**args):
            return o.exchange(dict(session="a"*64,seq=o.seq+1,hip_reserved=1,op=op,args=args))["value"]
        call("hello",seal=b.initial_banks.receipt,topology=named(b.model,"cpu")[2])
        call("begin",step=9,source=(3.,2.,2),routes=routes())
        with self.assertRaisesRegex(ValueError,"exact registered baseline and committed banks"):
            call("run",tokens=tokens(),route=None,full=False,force=False)
        self.assertEqual(len(seen),1);w=seen[0]
        self.assertFalse(w["training_checkpoint"]);self.assertFalse(w["release_admitted"])
        self.assertEqual(w["model_sha256"],model_digest(b.model))
        self.assertEqual(w["literal_cpu_bank_hashes"],b.hashes())
        self.assertEqual(w["reported_bank_hashes"],w["committed_bank_hashes"])
        self.assertTrue(torch.equal(w["tokens"][0],torch.from_numpy(tokens()[0])))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"witness.pt";torch.save(w,path)
            self.assertTrue(exact_tree(w,torch.load(path,map_location="cpu",weights_only=True)))
        self.assertEqual(b.calls,1);self.assertTrue(o.poisoned)

    def test_failed_witness_sink_cannot_reopen_transaction(self):
        def bad(_):raise OSError("fixture disk failure")
        b=Backend();o=NativeOwner(b,"a"*64,9,evidence_sink=bad)
        def call(op,**args):
            return o.exchange(dict(session="a"*64,seq=o.seq+1,hip_reserved=1,op=op,args=args))["value"]
        call("hello",seal=b.initial_banks.receipt,topology=named(b.model,"cpu")[2])
        call("begin",step=9,source=(3.,2.,2),routes=routes())
        with self.assertRaisesRegex(ValueError,"exact registered baseline and committed banks"):
            call("run",tokens=tokens(),route=None,full=False,force=False)
        self.assertTrue(o.poisoned);self.assertEqual(b.calls,1)
