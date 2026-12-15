"""Read-only observer for the accepted geometric P0 run.

Run by script path from a NEW checkout with explicit OLD checkout.
No training, no changes to original source/registration/checkpoints.
Original Leech-LILA: Anatolii Kornienko; DASHI extensions.
"""
import argparse,json,math,sys
from pathlib import Path

def context(a):
    sys.path.insert(0,str(a.checkout))
    from scripts.x369_corpus_admission import require,strict_json
    from scripts.x369_source_acceptance import source_identity
    from scripts.x369_geometric_p0 import chain
    from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
    s=strict_json(a.spec.read_bytes());mp=a.run/"registration.json"
    reg=strict_json(mp.read_bytes())
    require(reg["spec"]==s and source_identity(a.checkout,s["source_head"])==reg["source"],
            "accepted source/registration")
    end,last=chain(a.run,reg)
    require(0<a.step<=end and a.step in reg["schedule"],"committed step")
    return s,reg,sha(mp),end

def phase_summary(w):
    import torch
    if w.ndim!=2 or w.shape[0]!=1 or w.shape[1]%6:raise ValueError("C3 coefficient shape")
    d=w.shape[1]//2
    unary=w[0,:d].double();r=w[0,d:].double().reshape(-1,3)
    dc=r.mean(-1,keepdim=True).expand_as(r);phase=r-dc
    if not bool(torch.isfinite(w).all()):raise ValueError("nonfinite coefficient")
    return dict(unary_norm=float(unary.norm()),relational_norm=float(r.norm()),
        relational_dc_norm=float(dc.norm()),relational_phase_norm=float(phase.norm()),
        relational_nonzero=int(torch.count_nonzero(r)),phase_nonzero=int(torch.count_nonzero(phase)))

def load_step(a,s,reg,registration,t):
    import torch
    from scripts.x369_p0_active import load_model
    from scripts.x369_source_acceptance import model_digest
    from scripts.x369_corpus_admission import strict_json,require
    from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
    cp=a.run/f"step_{t:06d}.pt";rp=a.run/f"receipt_{t:06d}.json"
    q=strict_json(rp.read_bytes())
    require(q["registration_sha256"]==registration and q["checkpoint_sha256"]==sha(cp),
            "checkpoint binding")
    m=load_model(cp).eval()
    require(model_digest(m)==q["model_sha256"],"model identity")
    return m,q

def audit(a,s,reg,registration):
    import torch
    from scripts.x369_p0_active import admission,load_model,initialise
    from scripts.x369_geometric_p0 import transplant
    from scripts.x369_source_acceptance import model_digest
    from scripts.x369_corpus_admission import require
    import numpy as np
    assets=admission(s,a.spec.parent)
    base=load_model(assets["teacher"],assets.get("config"))
    # The initial transfer was already admitted by the immutable native
    # registration. Reconstruct its actual tensor state without rerunning
    # the GPU parity probe, and demand the same full model digest.
    if base.cfg.moe_route_geometry!="c2_c3_residual":
        from models.x369_fair_c3_residual import clone_c2_with_zero_c3_residual
        base=clone_c2_with_zero_c3_residual(base,"c2_c3_residual")
    base,_=initialise(base,s)
    require(model_digest(base)==reg["initial_model_sha256"],"initial model identity")
    prev={n:v.detach().cpu().clone() for n,v in base.state_dict().items()
          if n.endswith(".c3_residual_weight")}
    require(len(prev)==len(base.blocks),"all C3 layers")
    del base
    reports=[]
    for t in reg["schedule"]:
        if t>a.step:break
        m,q=load_step(a,s,reg,registration,t)
        now={n:v.detach().cpu() for n,v in m.state_dict().items() if n.endswith(".c3_residual_weight")}
        require(set(now)==set(prev),"C3 parameter keys")
        rows=[]
        for name,w in sorted(now.items()):
            delta=w.double()-prev[name].double()
            rows.append(dict(name=name,changed=not torch.equal(w,prev[name]),
                delta_norm=float(delta.norm()),**phase_summary(w)))
        tr=q["trace"][q["start_step"]:t]
        reports.append(dict(step=t,changes=rows,trace=[{k:v for k,v in x.items()
            if k in ("step","layer","parameter","route_accepted","route_cell_retained",
                     "route_proposal_changed","route_gradient_norm","head_accepted",
                     "accepted_sign","worker_proposal_accepted","affine_accepted","backward_calls")}
            for x in tr]))
        prev={k:v.clone() for k,v in now.items()};del m
    return dict(checkpoints=reports,phase_parameter_presence_only=True,
                functional_phase_effect_measured=False)

def federation(a,s,reg,registration):
    import torch,numpy as np
    from scripts.x369_p0_active import admission
    from scripts.x369_geometric_learning import task,kwargs
    from scripts.x369_local_geometric_federation import compare
    from scripts.train_lila_dense_gpu_smoke import assert_gpu
    from scripts.x369_corpus_admission import require
    m,q=load_step(a,s,reg,registration,a.step)
    gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
    require(gpu==reg["runtime"],"registered native runtime")
    assets=admission(s,a.spec.parent)
    rows=np.load(assets["dev_ids"],allow_pickle=False)
    require(2<=a.workers<=m.cfg.moe_experts and 2<=a.length<=rows.shape[1],"probe budget")
    ids=torch.as_tensor(rows[:1,:a.length].copy(),dtype=torch.long)
    groups=[list(range(i,m.cfg.moe_experts,a.workers)) for i in range(a.workers)]
    if reg["objective"]=="block":
        x,_,mask,corruption,p=task(ids,"block",min(reg["prefix"],a.length-1),s["seed"],reg["rounds"])
        out=compare(m,x,groups,"cuda:0",refinement=(ids[:,:p],a.length-p,reg["rounds"]),
            attention_mask=mask.cuda(),denoise_mask=corruption.cuda(),refinement_prefix=p,**kwargs(m))
    else:out=compare(m,ids,groups,"cuda:0",**kwargs(m))
    return dict(probe_length=a.length,**out)

def functional(a,s,reg,registration):
    """Fixed paired intervention; no training or model selection."""
    import torch,numpy as np
    from torch.nn import functional as F
    from scripts.x369_p0_active import admission
    from scripts.x369_geometric_learning import task,kwargs
    from scripts.x369_source_acceptance import model_digest
    from scripts.train_lila_dense_gpu_smoke import assert_gpu
    from scripts.x369_corpus_admission import require
    m,q=load_step(a,s,reg,registration,a.step)
    gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
    require(gpu==reg["runtime"],"registered native runtime")
    assets=admission(s,a.spec.parent)
    dev=np.load(assets["dev_ids"],allow_pickle=False)
    require(0<=a.row<len(dev),"development row")
    m.to("cuda:0").eval()
    params=[b.moe.c3_residual_weight for b in m.blocks]
    original=[w.detach().clone() for w in params]
    ids=torch.as_tensor(dev[a.row:a.row+1].copy(),device="cuda:0",dtype=torch.long)
    objective=a.eval_objective or reg["objective"]
    x,y,attn,mask,p=task(ids,objective,reg["prefix"],s["seed"]+1000003+a.row,reg["rounds"])
    def observe():
        routes=[];weights=[];attached=[]
        for b in m.blocks:
            core=b.moe
            require(not hasattr(core,"_selected_credit_observer"),"observer already attached")
            def record(_x,_h,idx,w,_v,_h1):
                routes.append(idx.detach().cpu());weights.append(w.detach().cpu())
            core._selected_credit_observer=record;attached.append(core)
        try:
            z=m(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=p,**kwargs(m))[0]
            require(bool(torch.isfinite(z).all()),"finite logits")
            z=z.flatten(0,1) if mask is None else z[mask]
            t=y.flatten() if mask is None else y[mask]
            return z.cpu(),routes,weights,float(F.cross_entropy(z,t)),int((z.argmax(-1)==t).sum()),t.numel()
        finally:
            for core in attached:delattr(core,"_selected_credit_observer")
    with torch.no_grad():
        base=observe();results=[]
        try:
            for name in ("dc_only","zero_residual"):
                for w,v in zip(params,original):
                    w.copy_(v)
                    if name=="zero_residual":w.zero_()
                    else:
                        d=w.shape[-1]//2
                        u=v[:,d:].reshape(-1,3).double()
                        w[:,d:].copy_(u.mean(-1,keepdim=True).expand_as(u).reshape(1,d).to(w.dtype))
                trial=observe()
                require(len(base[1])==len(trial[1]) and base[5]==trial[5],"matched sites/targets")
                results.append(dict(arm=name,ce_nats=trial[3],ce_minus_full=trial[3]-base[3],
                    top1_correct=trial[4],logit_max_error=float((trial[0].double()-base[0].double()).abs().max()),
                    same_token_argmax=torch.equal(trial[0].argmax(-1),base[0].argmax(-1)),
                    changed_ordered_route_rows=sum(int((i!=j).any(-1).sum()) for i,j in zip(base[1],trial[1])),
                    mixture_max_error=max(float((i.double()-j.double()).abs().max()) for i,j in zip(base[2],trial[2]))))
        finally:
            for w,v in zip(params,original):w.copy_(v)
        require(model_digest(m)==q["model_sha256"],"checkpoint restored")
    return dict(objective=objective,development_row=a.row,target_tokens=base[5],
        full_ce_nats=base[3],full_top1_correct=base[4],interventions=results,
        full_development_coverage=False,learned_semantic_action_certified=False,
        counterfactual_checkpoint_published=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("phase","federation","functional"))
    for k in ("checkout","spec","run","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--step",type=int,required=True);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--length",type=int,default=8)
    p.add_argument("--row",type=int,default=0)
    p.add_argument("--eval-objective",choices=("ar","block"))
    a=p.parse_args()
    for k in ("checkout","spec","run","output"):setattr(a,k,getattr(a,k).resolve())
    if a.output.is_relative_to(a.run):raise ValueError("separate observer output required")
    if __package__:raise ValueError("invoke by direct script path for pinned source isolation")
    sys.path.insert(0,str(a.checkout))
    from scripts.x369_p0_learner import run_lock
    from scripts.run_x369_ordered_campaign import exclusive_json
    from scripts.x369_source_acceptance import source_identity
    from scripts.gfx803_moe_gpu_gate import file_sha256
    with run_lock(a.run):
        s,reg,registration,end=context(a)
        result={"phase":audit,"federation":federation,"functional":functional}[a.action](a,s,reg,registration)
        if source_identity(a.checkout,s["source_head"])!=reg["source"] or file_sha256(a.run/"registration.json")!=registration:
            raise ValueError("source changed")
        result.update(schema="x369.geometric-pinned-observer.v1",action=a.action,
            registration_sha256=registration,step=a.step,source_head=s["source_head"],release_admitted=False)
        exclusive_json(a.output,result);print(json.dumps(result,allow_nan=False))
if __name__=="__main__":main()
