"""Frozen historical recurrence/readout intervention on actual native paths.

Reuse the original donor restore, effective-weight fold, full recurrent
probe and independently owned phase diagnostics. No source mutation,
training, F5, or claim of nonlinear equivariance.
"""
import argparse, json
from pathlib import Path
import torch
from scripts.x369_translate_paired_checkpoint import restore,effective_dense,exclusive
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.x369_ordered_checkpoint import trace_probe
from scripts.x369_affine_phase_components import edit,require
from scripts.run_x369_ordered_campaign import sha
from scripts.audit_x369_joint_action import select_contexts,task_digest
from scripts.run_x369_geometry_training_gpu import groups
from scripts.train_x369_ordered_action import batch
from scripts.audit_x369_learning_phases import phase_audit

@torch.no_grad()
def compare(old,new,rows,device,batch_size):
    results={}
    for split in ("train","composition"):
        stats=dict(rows=0,steps=0,route_mismatch=0,sign_mismatch=0,
                   history_max=0.,output_max=0.,weight_max=0.,
                   logit_max=[0.]*3,old_correct=[0]*3,new_correct=[0]*3,
                   old_ce=[0.]*3,new_ce=[0.]*3)
        for rs in groups([r for r in rows if r["split"]==split]).values():
            for i in range(0,len(rs),batch_size):
                s,o,y=batch(rs[i:i+batch_size],"signed",device,torch.float32)
                h,k=old.initial(s),new.initial(s)
                stats["rows"]+=len(s)
                for t in range(o.shape[1]):
                    v,h,ids,signs,w=old.advance(o[:,t],h)
                    z,k,jds,jsigns,jw=new.advance(o[:,t],k)
                    require(all(bool(torch.isfinite(x).all()) for x in (v,h,w,z,k,jw)),
                            "nonfinite recurrence")
                    stats["steps"]+=len(s)
                    stats["route_mismatch"]+=int((ids!=jds).reshape(len(s),-1).any(1).sum())
                    stats["sign_mismatch"]+=int((signs!=jsigns).reshape(len(s),-1).any(1).sum())
                    for name,a,b in (("history_max",h,k),("output_max",v,z),("weight_max",w,jw)):
                        stats[name]=max(stats[name],float((a-b).abs().max()))
                a,c=old.consume(v,h),new.consume(z,k)
                for j,(p,q) in enumerate(zip(a,c)):
                    require(bool(torch.isfinite(p).all()) and bool(torch.isfinite(q).all()),"nonfinite consumer")
                    stats["logit_max"][j]=max(stats["logit_max"][j],float((p-q).abs().max()))
                    for prefix,tensor in (("old",p),("new",q)):
                        top=tensor==tensor.amax(-1,keepdim=True)
                        stats[prefix+"_correct"][j]+=int(((top.sum(-1)==1)&top.gather(1,y[:,j,None]).squeeze(1)).sum())
                        stats[prefix+"_ce"][j]+=float(torch.nn.functional.cross_entropy(tensor,y[:,j],reduction="sum"))
        require(stats["rows"]>0,"empty split")
        for key in ("old_ce","new_ce"):stats[key]=[x/stats["rows"] for x in stats[key]]
        results[split]=stats
    return results

def run(a):
    require(min(a.contexts,a.batch_size,a.phase_pairs)>0 and 1<=a.phase_horizon<=3,"audit scope")
    require(not a.output.exists(),"fresh output")
    require(sha(a.phase_receipt)==a.phase_receipt_sha256,"phase receipt identity")
    require(torch.cuda.is_available() and bool(torch.version.hip) and
            torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx803"),"native gfx803 required")
    device=torch.device("cuda",0);root=Path(__file__).resolve().parents[1]
    source=source_identity(root,a.source_head)
    old,meta,rows,original_probe=restore(a,root,device);before=model_digest(old)
    dense,folded=effective_dense(old)
    folded_probe=trace_probe(dense,rows,device,torch.float32)
    require(folded_probe==original_probe,"effective dense fold changed original trace")
    components=edit(dense,a.scope,a.arm)
    report=compare(old,dense,select_contexts(rows,a.contexts),device,a.batch_size)
    phase=None
    if a.phase:
        # Independently fit the edited model, not the donor chart.
        phase=phase_audit(dense,rows,device,torch.float32,
                          contexts=a.contexts,pairs=a.phase_pairs,horizon=a.phase_horizon)
    require(model_digest(old)==before and source_identity(root,a.source_head)==source,
            "donor or source mutated")
    receipt=dict(schema="x369.affine-phase-intervention.v1",source=source,
        checkpoint_sha256=a.sha256,phase_manifest_sha256=a.phase_manifest_sha256,
        phase_receipt_sha256=a.phase_receipt_sha256,step=meta["steps"],
        historical_arm={k:meta[k] for k in ("mode","seed","null","ternary","paired")},
        scope=a.scope,arm=a.arm,task_sha256=task_digest(rows),contexts=a.contexts,
        batch_size=a.batch_size,original_probe=original_probe,folded_probe=folded_probe,
        fold_parity_on_probe=True,folded_operators=folded,components=components,
        scores=report,phase=phase,phase_pairs=a.phase_pairs,phase_horizon=a.phase_horizon,
        training_steps=0,nonlinear_conjugacy=False,release_admitted=False)
    exclusive(a.output,(json.dumps(receipt,sort_keys=True,allow_nan=False)+"\n").encode())
    return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","phase-manifest","phase-receipt","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("sha256","source-head","phase-manifest-sha256","phase-receipt-sha256"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--scope",choices=("experts","transitions","readout","joint"),required=True)
    p.add_argument("--arm",choices=("full","equivariant","residual","relative_phase"),required=True)
    p.add_argument("--contexts",type=int,default=2)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--phase",action="store_true")
    p.add_argument("--phase-pairs",type=int,default=16)
    p.add_argument("--phase-horizon",type=int,default=1)
    a=p.parse_args();r=run(a)
    print(json.dumps(dict(scope=r["scope"],arm=r["arm"],step=r["step"],release_admitted=False)))
if __name__=="__main__":main()
