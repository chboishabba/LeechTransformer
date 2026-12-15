import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from scripts.x369_resident_language_retention import contract,identity_for,read_prefix
from scripts.x369_p0_pinned_eval import evaluate_slice,merge

class ResidentLanguageRetention(unittest.TestCase):
    def test_contract_and_exact_resume(self):
        s=dict(language_retention=dict(p0_spec=dict(sha256="spec"),shard_rows=4),
               lila=dict(tokenizer=dict(sha256="tok"),mode="student"))
        original=dict(schema="x369.p0-active.v1",tokenizer=dict(sha256="tok"),
                      mode="student",use_resonator=False,train_ids=dict(sha256="tr"),
                      dev_ids=dict(sha256="dev"),batch=2)
        common=contract(s,original)
        ident=identity_for(common,"manifest",0,None,"final")
        for change in (dict(mode="deployed"),dict(use_resonator=True),dict(batch=3),
                       dict(train_ids=dict(sha256="dev")),dict(tokenizer=dict(sha256="other"))):
            with self.assertRaises(ValueError):contract(s,dict(original,**change))
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for lo,hi in ((0,4),(4,7)):
                q=dict(identity=ident,start=lo,end=hi,target_tokens=3*(hi-lo),
                       top1_correct=hi-lo,loss_sum=float(hi-lo),seconds=1.)
                (d/f"rows_{lo:06d}.json").write_text(json.dumps(q))
                pos,r=read_prefix(d,ident,7,4);self.assertEqual(pos,hi)
                if hi==4:
                    with self.assertRaises(ValueError):merge(r,ident,7,4)
            self.assertEqual(merge(r,ident,7,4)["target_tokens"],21)
            with self.assertRaises(ValueError):read_prefix(d,dict(ident,revision=1),7,4)

    def test_shared_next_token_evaluator(self):
        class Model(torch.nn.Module):
            def forward(self,x,**kw):
                return (torch.nn.functional.one_hot((x+1)%5,5).double()*3,)
        model=Model().eval();rows=np.array([[0,1,2,3],[1,2,4,0],[4,0,1,2]])
        expected=torch.nn.functional.cross_entropy(
            model(torch.tensor(rows[:,:-1]))[0].flatten(0,1),
            torch.tensor(rows[:,1:]).flatten(),reduction="sum").item()
        calls=[]
        result=evaluate_slice(model,rows,0,3,2,{},"cpu",lambda:calls.append(True))
        self.assertAlmostEqual(result["loss_sum"],expected)
        self.assertEqual(result["target_tokens"],9)
        self.assertEqual(result["top1_correct"],8)
        self.assertEqual(len(calls),3)
        def refuse():raise TimeoutError()
        with self.assertRaises(TimeoutError):evaluate_slice(model,rows,0,3,2,{},"cpu",refuse)
