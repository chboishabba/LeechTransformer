"""Exercise the actual baseline scheduler with mocked native children.
This does not substitute for the real native preflight or source assets.
"""
import contextlib,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scripts import x369_geometric_campaign as campaign

class BaselineOnly(unittest.TestCase):
    def test_baseline_no_updates_and_stale_receipt_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=root/"run";p=root/"spec.json";dev=root/"dev.npy"
            np.save(dev,np.array([[1,2,3,4],[4,3,2,1]],dtype=np.int64))
            s=dict(source_head="fixture",steps=2,chunk_steps=1,
                dev_ids=dict(path=str(dev),sha256=campaign.sha(dev)))
            p.write_text(json.dumps(s))
            a=SimpleNamespace(spec=p,output=d,arm=["ar_adamw","ar_adaptive_unified"],
                timeout=90,chunks=1,eval_rows=1,every=1,prefix=2,rounds=4,
                sigma=.001,workers=2,language_quality=False,preflight=False,baseline_only=True)
            calls=[]
            def invoke(args,arm,action,*extra):
                calls.append((arm,action))
                path=d/arm;path.mkdir(exist_ok=True)
                mp=path/"registration.json"
                if not mp.exists():mp.write_text(json.dumps(dict(initial_model_sha256="model",schedule=[1,2])))
                sha=campaign.sha(mp)
                def write(name,q):name.write_text(json.dumps(q))
                if action=="preflight":
                    case=extra[1]
                    write(path/f"preflight_000000_{case}.json",dict(case=case,step=0,
                        registration_sha256=sha,model_before_sha256="model",checkpoint_written=False))
                elif action=="quality_eval_v2":
                    write(path/"dev_quality_v2_ar_000000.json",dict(complete=True,target_tokens=6,
                        ce_nats=2.,top1_correct=1,identity=dict(step=0,objective="ar",
                        ids_sha256=s["dev_ids"]["sha256"],model_sha256="model",registration_sha256=sha)))
                elif action=="generate":
                    x=dict(zip(extra[::2],extra[1::2]))
                    write(Path(x["--generation-receipt"]),dict(step=0,model_sha256="model",
                        registration_sha256=sha,generation_policy=dict(prompt=x["--prompt"],
                            decode=x["--decode"],max_tokens=int(x["--max-tokens"]))))
                else:raise AssertionError("baseline requested "+action)
            with patch.object(campaign,"source_identity"),patch("scripts.x369_p0_active.admission"),\
                    patch.object(campaign,"run_lock",side_effect=lambda _:contextlib.nullcontext()),\
                    patch.object(campaign,"invoke",side_effect=invoke):
                campaign.advance(a)
                self.assertEqual(len(calls),12)
                self.assertFalse(list(d.rglob("step_*.pt")))
                self.assertFalse(any(action=="train" for _,action in calls))
                calls.clear();campaign.advance(a);self.assertEqual(calls,[])
                f=d/"ar_adamw"/"dev_quality_v2_ar_000000.json"
                q=json.loads(f.read_text());q["identity"]["model_sha256"]="stale";f.write_text(json.dumps(q))
                with self.assertRaises(ValueError):campaign.advance(a)
                self.assertEqual(calls,[])

if __name__=="__main__":unittest.main()
