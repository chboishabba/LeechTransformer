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
