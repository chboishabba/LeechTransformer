"""CPU-only tests of literal bank bytes and snapshot refusal."""
import unittest
import numpy as np
import torch
from models.x369_bank_snapshot import InitialBanks,Recipe,literal_bytes,names_and_aliases,recipes
from scripts.x369_source_acceptance import model_digest
from tests.test_x369_geometric_p0 import fixture

class InitialBankTests(unittest.TestCase):
    def test_literal_signed_zero_and_transpose(self):
        t=torch.tensor([[1.,-0.,2.],[3.,4.,5.]])
        actual=literal_bytes(Recipe((t,),((t,True),),"literal"))
        self.assertEqual(actual,t.T.contiguous().numpy().tobytes())
        self.assertEqual(np.frombuffer(actual,dtype=np.uint32)[2],0x80000000)
        with self.assertRaises(ValueError):
            literal_bytes(Recipe((t,),(),"native_normalized_basis"))
    def test_original_fixture_complete_literal_inventory(self):
        m=fixture().eval();snap=InitialBanks(m,model_digest(m))
        self.assertEqual(set(snap.manifest["banks"]),set(recipes(m,"cpu")))
        self.assertNotIn("basis",snap._raw)
        for n,r in recipes(m,"cpu").items():
            if r.kind=="native_normalized_basis":continue
            if r.kind=="chart24":expected=r.tensors[0][:24,:24].detach().contiguous().numpy().tobytes()
            else:expected=torch.cat([(t.detach().T if tr else t.detach()).reshape(-1)
                for t,tr in r.layout]).numpy().tobytes()
            self.assertEqual(snap._raw[n],expected,n)
        with self.assertRaises(ValueError):snap.array("embedding",(),())
        with self.assertRaises(ValueError):snap.complete()
    def test_snapshot_does_not_alias_live_parameter(self):
        m=fixture().eval();snap=InitialBanks(m,model_digest(m))
        old=snap._raw["embedding"]
        with torch.no_grad():m.tok_emb.weight.add_(1)
        self.assertEqual(snap._raw["embedding"],old)
        with self.assertRaises(ValueError):InitialBanks(m,snap.manifest["model_sha256"])
    def test_alias_topology_rejects_changed_tie(self):
        m=torch.nn.Module();m.a=torch.nn.Parameter(torch.ones(2));m.b=m.a
        _,a=names_and_aliases(m,"cpu")
        m.b=torch.nn.Parameter(m.a.detach().clone());_,b=names_and_aliases(m,"cpu")
        self.assertNotEqual(a,b)
    def test_readonly_and_revision_rejection(self):
        from models.x369_bank_snapshot import signature
        m=fixture().eval();snap=InitialBanks(m,model_digest(m))
        r=recipes(m,"cpu")["embedding"]
        # Simulated seal metadata only; no native acceptance claimed.
        snap._signatures={"embedding":tuple(signature(t) for t in r.tensors)}
        snap._layouts={"embedding":tuple((id(t),tr) for t,tr in r.layout)}
        arr=snap.array("embedding",r.tensors,r.layout)
        self.assertFalse(arr.flags.writeable)
        with torch.no_grad():m.tok_emb.weight.add_(1)
        with self.assertRaises(ValueError):snap.array("embedding",r.tensors,r.layout)

    def test_exact_initial_values_no_pack_callable(self):
        from models.x369_bank_snapshot import signature
        m=fixture().eval();snap=InitialBanks(m,model_digest(m))
        catalogue=recipes(m,"cpu")
        # A stand-in basis only exercises manifest mechanics, never native proof.
        snap._raw["basis"]=bytes(4)
        snap._signatures={n:tuple(signature(t) for t in r.tensors) for n,r in catalogue.items()}
        snap._layouts={n:tuple((id(t),tr) for t,tr in r.layout) for n,r in catalogue.items()}
        def forbidden():raise AssertionError("initial bind must not repack")
        banks={n:(r.tensors,forbidden) for n,r in catalogue.items()}
        layouts={n:r.layout for n,r in catalogue.items() if r.layout}
        values=snap.initial_values(banks,layouts);snap.complete()
        self.assertEqual({n:v.tobytes() for n,v in values.items()},snap._raw)
        self.assertTrue(all(not v.flags.writeable for v in values.values()))
        with torch.no_grad():m.tok_emb.weight.add_(1)
        with self.assertRaises(ValueError):snap.initial_values(banks,layouts)

    def test_live_seal_readonly_hash_owner_and_copy_on_write(self):
        from types import MappingProxyType
        from models.x369_bank_snapshot import signature,writable_bank,digest
        m=fixture().eval();snap=InitialBanks(m,model_digest(m))
        catalogue=recipes(m,"cpu")
        # Synthetic basis only exercises the already-sealed byte owner.
        # No claim that this is the actual HIP normalization.
        snap._raw["basis"]=bytes(4)
        snap._raw=MappingProxyType(dict(snap._raw))
        snap._sealed_hashes=MappingProxyType({n:digest(v) for n,v in snap._raw.items()})
        snap.receipt={"bank_hashes":dict(snap._sealed_hashes)}
        snap._live_peer_imported=True
        snap._signatures={n:tuple(signature(t) for t in r.tensors) for n,r in catalogue.items()}
        snap._layouts={n:tuple((id(t),tr) for t,tr in r.layout) for n,r in catalogue.items()}
        banks={n:(r.tensors,None) for n,r in catalogue.items()}
        layouts={n:r.layout for n,r in catalogue.items() if r.layout}
        values,hashes=snap.initial_values_and_hashes(banks,layouts)
        self.assertEqual(hashes,{n:digest(a.tobytes()) for n,a in values.items()})
        self.assertTrue(all(a.base is snap._raw[n] for n,a in values.items()))
        with self.assertRaises(TypeError):snap._raw["embedding"]=b"changed"
        old=values["embedding"];new=writable_bank(old)
        new.view(np.uint32)[0]^=1
        self.assertNotEqual(new.tobytes(),old.tobytes())
        self.assertEqual(digest(old.tobytes()),hashes["embedding"])
        self.assertIs(writable_bank(new),new)
        snap.receipt["bank_hashes"]["embedding"]="changed"
        with self.assertRaises(ValueError):snap.initial_values_and_hashes(banks,layouts)

    def test_changed_storage_incidence_not_packed_bank_clique(self):
        from models.x369_spv_model import fingerprint,changed_bank_closure
        a=torch.tensor([1.]);b=torch.tensor([2.]);c=torch.tensor([3.])
        alias=a.view_as(a)
        banks={"mixed":((a,b),None),"a_alias":((alias,),None),
               "unrelated":((b,c),None),"empty":((),None)}
        def state():return {n:tuple(fingerprint(v) for v in ts) for n,(ts,_) in banks.items()}
        before=state()
        self.assertEqual(changed_bank_closure(banks,before,before),set())
        a.add_(1)
        self.assertEqual(changed_bank_closure(banks,before,state()),{"mixed","a_alias"})
        before=state();b.add_(1)
        self.assertEqual(changed_bank_closure(banks,before,state()),{"mixed","unrelated"})
        before=state();del before["mixed"]
        self.assertEqual(changed_bank_closure(banks,before,state()),{"mixed","a_alias","unrelated"})
        before=state();del before["empty"]
        self.assertEqual(changed_bank_closure(banks,before,state()),{"empty"})
        with self.assertRaises(ValueError):changed_bank_closure(banks,{},{"mixed":()})
        before=state();before["mixed"]=()
        with self.assertRaises(ValueError):changed_bank_closure(banks,before,state())

    def test_live_join_refuses_cpu_and_missing_native_seal(self):
        m=fixture().eval();snap=InitialBanks(m,model_digest(m))
        with self.assertRaises(ValueError):snap.verify_live_join(m,{"model_sha256":model_digest(m)})
        # A CPU fixture cannot manufacture HIP authority, even when
        # private metadata is filled. Physical positive remains a gate.
        snap._signatures={}
        snap._native_seal_bytes="{}"
        with self.assertRaises(ValueError):snap.verify_live_join(m,{})
