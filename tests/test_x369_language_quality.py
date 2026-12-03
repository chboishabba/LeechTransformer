"""AR language quality receipts and actual exposure accounting."""
import unittest,json,tempfile
from pathlib import Path
import numpy as np
import torch
from scripts.x369_geometric_p0 import evaluate
from scripts.x369_geometric_campaign import trace_summary,matched_language,child_summary,require_dev_identity

class Fixed(torch.nn.Module):
    class Cfg:
        lambda_geo=0.
        moe_guarded_ffn=False
    cfg=Cfg()
    def forward(self,x,**kwargs):
        # Predict successor mod 5, exact on two of three targets.
        z=torch.nn.functional.one_hot((x+1)%5,5).double()*2
        return z,z,None,None

class LanguageQuality(unittest.TestCase):
    def test_same_ce_with_new_accuracy(self):
        rows=np.array([[0,1,2,0]],dtype=np.int64)
        reg=dict(spec=dict(seed=41),objective="ar",prefix=0,rounds=1)
        old=evaluate(Fixed(),rows,reg,"cpu",0,1)
        new=evaluate(Fixed(),rows,reg,"cpu",0,1,quality=True)
        self.assertEqual(new.pop("top1_correct"),2)
        self.assertEqual(new.pop("top1_accuracy"),2/3)
        self.assertEqual(old,new)

    def test_exposure_alignment(self):
        def arm(seconds,rows):
            trace=[dict(step=1,target_tokens=6,seconds=seconds,row_indices=rows,
                tokens_per_second=6/seconds,peak_bytes=100)]
            def point(step,ce,correct):
                return dict(identity=dict(step=step,objective="ar",model_sha256=str(step)),
                    target_tokens=9,ce_nats=ce,top1_correct=correct,top1_accuracy=correct/9)
            return dict(start=0,training=trace_summary(trace),development=[point(0,3.,1),point(1,2.8,2)])
        r=matched_language(dict(a=arm(2.,[0,0]),b=arm(4.,[0,1])),10)
        self.assertEqual(len(r["matched"]),2)
        q=r["matched"][-1]["arms"]
        self.assertEqual(q["a"]["segment_distinct_rows"],1)
        self.assertEqual(q["b"]["segment_row_coverage"],.2)
        self.assertEqual(q["a"]["segment_equivalent_passes"],.2)
        self.assertEqual(q["b"]["segment_train_seconds"],4.)
        self.assertFalse(r["release_admitted"])
        self.assertFalse(r["generation_quality_measured"])

    def test_child_attempt_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=root/"runtime";d.mkdir()
            for i,status in enumerate(("complete","timeout",None)):
                event=dict(schema="x369.campaign.child.v1",campaign_sha256="fixture",
                    attempt=i,arm="ar_adamw",action="train",args=[],timeout_seconds=90)
                (d/f"attempt_{i:08d}_start.json").write_text(json.dumps(event))
                if status is not None:
                    (d/f"attempt_{i:08d}_finish.json").write_text(json.dumps(dict(event,status=status,elapsed_seconds=2.+i)))
            r=child_summary(root,"fixture");a=r["by_arm_action"]["ar_adamw"]["train"]
            self.assertEqual(a["completed"],1);self.assertEqual(a["timeouts"],1)
            self.assertEqual(r["observed_child_seconds"],5.)
            self.assertEqual(len(r["unfinished"]),1)

    def test_stale_development_cannot_authorize_training(self):
        import copy
        q=dict(complete=True,target_tokens=9,ce_nats=1.0,
            identity=dict(step=0,objective="ar",ids_sha256="data",model_sha256="model",registration_sha256="reg"))
        args=dict(step=0,objective="ar",ids_sha="data",model_sha="model",registration_sha="reg",targets=9)
        require_dev_identity(q,**args)
        for key in q["identity"]:
            stale=copy.deepcopy(q);stale["identity"][key]="wrong"
            with self.assertRaises(ValueError):require_dev_identity(stale,**args)
        for key,value in (("complete",False),("target_tokens",8),("target_tokens",True),("ce_nats",float("nan")),("ce_nats",-1.)):
            stale=dict(q,**{key:value})
            with self.assertRaises(ValueError):require_dev_identity(stale,**args)

if __name__=="__main__":unittest.main()
