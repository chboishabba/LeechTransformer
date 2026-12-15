"""Read-only historical seed geometry at one authenticated checkpoint.
Original Leech-LILA: Anatolii Kornienko; DASHI extension.
Reuse original trace restore and exact Reynolds split. No training or release.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from scripts.x369_translate_paired_checkpoint import restore, seed_weld, exclusive
from scripts.x369_translation_repair import exact_seed_split
from scripts.x369_source_geometry import SourceGeometryOrderedLearner
from scripts.x369_source_acceptance import source_identity, model_digest
from scripts.audit_x369_joint_action import select_contexts
from scripts.train_x369_ordered_action import batch
from scripts.run_x369_geometry_training_gpu import groups

def split_matrices(seed, experts, width, *, null_seed=719):
    """Exact projection of actual seed and a predeclared random complement."""
    import sympy as S
    info=exact_seed_split(seed,experts,width)
    B=S.Matrix(seed["historical_basis"])
    E=S.Matrix(info["equivariant_basis"]); R=S.Matrix(info["retained_residual"])
    rng=random.Random(null_seed)
    random_basis=[[str(rng.randrange(-16,17)) for _ in range(B.cols)] for _ in range(B.rows)]
    random_info=exact_seed_split(dict(seed,historical_basis=random_basis),experts,width)
    N=S.Matrix(random_info["retained_residual"])
    nr=sum(x*x for x in R); nn=sum(x*x for x in N)
    if nr and not nn: raise ValueError("zero null complement")
    # Scaling for a norm-matched control occurs in real/native approximation.
    scale=S.sqrt(nr/nn) if nn else S.Integer(0)
    return info, {"reopened":B,"equivariant":E,"residual":R,
                  "equivariant_plus_null":E+scale*N}

@torch.no_grad()
def rollout(model, seed, ops, basis=None):
    if basis is None: h=model.initial(seed)
    else:
        if seed.ndim!=2 or seed.shape[1]!=9 or not bool((seed[:,6:]==0).all()):
            raise ValueError("outside signed seed image")
        h=(seed[:,:6]@basis).reshape(-1,model.experts,2,model.width)
    for t in range(ops.shape[1]):
        y,h,*_=model.advance(ops[:,t],h)
    return model.consume(y,h),h

@torch.no_grad()
def measure(model,rows,bases,device,batch_size):
    arms={"original":None,**bases}
    results={}
    for split in ("train","composition"):
        stats={k:dict(rows=0,unique_correct=[0]*3,ce=[0.]*3,
                      history_max=0.,logit_max=[0.]*3) for k in arms}
        for rs in groups([r for r in rows if r["split"]==split]).values():
            for i in range(0,len(rs),batch_size):
                seed,ops,labels=batch(rs[i:i+batch_size],"signed",device,torch.float32)
                ref,rh=rollout(model,seed,ops)
                for k,b in arms.items():
                    logits,h=(ref,rh) if k=="original" else rollout(model,seed,ops,b)
                    s=stats[k];s["rows"]+=len(seed)
                    if not all(torch.isfinite(v).all() for v in (*logits,h)):
                        raise ValueError("nonfinite intervention")
                    s["history_max"]=max(s["history_max"],float((h-rh).abs().max()))
                    for j,v in enumerate(logits):
                        top=v==v.amax(-1,keepdim=True)
                        s["unique_correct"][j]+=int(((top.sum(-1)==1)&top.gather(1,labels[:,j,None]).squeeze(1)).sum())
                        s["ce"][j]+=float(F.cross_entropy(v,labels[:,j],reduction="sum"))
                        s["logit_max"][j]=max(s["logit_max"][j],float((v-ref[j]).abs().max()))
        for s in stats.values():
            if not s["rows"]: raise ValueError("empty probe split")
            s["ce"]=[v/s["rows"] for v in s["ce"]]
        results[split]=stats
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","phase-manifest","phase-receipt","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("sha256","source-head","phase-manifest-sha256","phase-receipt-sha256"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--contexts",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--null-seed",type=int,default=719)
    a=p.parse_args()
    if min(a.contexts,a.batch_size)<1 or a.output.exists(): p.error("invalid scope or existing output")
    from scripts.x369_corpus_admission import digest
    if digest(a.phase_receipt.read_bytes())!=a.phase_receipt_sha256:raise ValueError("phase receipt identity")
    if not torch.cuda.is_available() or not torch.version.hip or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx803"):
        raise RuntimeError("native gfx803 required")
    device=torch.device("cuda",0);root=Path(__file__).resolve().parents[1]
    source=source_identity(root,a.source_head)
    old,meta,rows,probe=restore(a,root,device);before=model_digest(old)
    # A supplies the canonical seed image only; no new model forward.
    canonical=SimpleNamespace(experts=old.experts,width=old.width)
    seed=seed_weld(old,canonical)
    split,mats=split_matrices(seed,old.experts,old.width,null_seed=a.null_seed)
    bases={k:torch.tensor([[float(x) for x in row] for row in m.tolist()],
                          dtype=torch.float32,device=device) for k,m in mats.items()}
    # Compare realized FP32 interventions; exact rational geometry is separate.
    residual_norm=float(bases["residual"].double().norm())
    null_norm=float((bases["equivariant_plus_null"].double()-bases["equivariant"].double()).norm())
    report=measure(old,select_contexts(rows,a.contexts),bases,device,a.batch_size)
    if model_digest(old)!=before or source_identity(root,a.source_head)!=source:
        raise RuntimeError("source or donor mutated")
    out=dict(schema="x369.historical-seed-intervention.v1",source=source,
             checkpoint_sha256=a.sha256,phase_manifest_sha256=a.phase_manifest_sha256,
             phase_receipt_sha256=a.phase_receipt_sha256,step=meta["steps"],
             arm={k:meta[k] for k in ("mode","seed","null","ternary","paired")},
             probe=probe,contexts=a.contexts,null_seed=a.null_seed,seed=seed,split=split,
             scores=report,native_residual_norm=residual_norm,native_null_norm=null_norm,
             native_null_norm_error=abs(residual_norm-null_norm),
             training_steps=0,optimizer_migrated=False,
             phase_sequence_certified=False,release_admitted=False,
             scope="frozen historical seed only; original vs reopened FP32 is a separate numerical control")
    exclusive(a.output,(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n").encode())

if __name__=="__main__":main()
