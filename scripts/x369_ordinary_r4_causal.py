"""Native ordinary-corpus R4 checkpoint intervention, no training.
Router-only edits reuse the source hook; local matching is measured on
unchanged baseline inputs. End-to-end histories may diverge subsequently.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from models.x369_fair_c3_residual import clone_c2_with_zero_c3_residual
from models.trialectic_wave_prior import rotate3
from models.c3_matched_router_control import matched_displacement_random_x,matched_mixed_orientation_c3_x
from scripts.x369_ordinary_r4 import load_source,freeze,frozen_hash,probe,probe_hash,evaluate
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.lila_dense_training_parity import validate_tokens
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.run_x369_ordered_campaign import exclusive_json

ACTIONS=("c3_relative_shift","c3_feature_exact_mixed_orientation_x","c3_matched_displacement_random_x")

@torch.no_grad()
def composite_features(m,x,h):
    # Same source-owned formulas and q mask, with the original expert expansion.
    from models.trialectic_wave_prior import (trialectic_router_invariants,
        directed_trialectic_invariants,q_gated_mixed_c3_mask,q_gated_mixed_c3_x)
    a=x[:,None,:].expand_as(h)
    base=torch.cat((a.abs(),h.abs()),-1)
    mask=None
    if m.route_geometry=="c2_c2_residual":extra=base
    else:
        if m.route_geometry=="c2_c3_residual":z=rotate3(a)
        elif m.route_geometry=="c2_c3_mixed_null_residual":
            mask=q_gated_mixed_c3_mask(a,m._c3_mixed_null_mask)
            z=q_gated_mixed_c3_x(a,m._c3_mixed_null_mask)
        else:raise ValueError("not R4 residual geometry")
        extra=torch.cat((trialectic_router_invariants(z),directed_trialectic_invariants(z,h)),-1)
    logits=m.router(base).squeeze(-1)+m.expert_bias+torch.nn.functional.linear(
        extra,m.c3_residual_weight).squeeze(-1)
    return base,extra,mask,logits

def feature_delta_audit(m,x,h,z):
    from models.trialectic_wave_prior import directed_c3_displacement_energy_exact
    a,b,mask,u=composite_features(m,x,h)
    c,d,other,v=composite_features(m,z,h)
    base=(c.double()-a.double()).square().sum(-1)
    residual=(d.double()-b.double()).square().sum(-1)
    abs_x=x.double().abs().reshape(len(x),-1,3)
    expected_base=(abs_x-abs_x.roll(-1,-1)).square().sum((-1,-2))[:,None]
    expected_extra=expected_base if m.route_geometry=="c2_c2_residual" else (
        directed_c3_displacement_energy_exact(x.double(),h.double()))
    diff=v.double()-u.double()
    centered=diff-diff[:,:1]
    return dict(base_energy_defect=float((base-expected_base).abs().max()),
        residual_energy_defect=float((residual-expected_extra).abs().max()),
        gate_changes=0 if mask is None else int((mask!=other).sum()),
        centered_score_displacement=float(centered.square().sum(-1).sqrt().max()),
        ideal_metric_is_not_native_error_bound=True)

@torch.no_grad()
def local_audit(model,rows,layer,seed,device):
    m=model.blocks[layer].moe;old=m.select_source_experts
    prior=(getattr(m,"route_probe_action",None),getattr(m,"route_probe_seed",41))
    stats={k:dict(states=0,route_changes=0,weight_l1=0.,max_norm_error=0.,
                  max_displacement_error=0.,base_energy_defect=0.,residual_energy_defect=0.,
                  gate_changes=0,centered_score_displacement=0.) for k in ACTIONS}
    def capture(x,h):
        m.route_probe_action=None
        ids,w=old(x,h)
        y=rotate3(x)
        candidates=(y,matched_mixed_orientation_c3_x(x,seed=seed),
                    matched_displacement_random_x(x,seed=seed))
        for action,z in zip(ACTIONS,candidates):
            m.route_probe_action=action;m.route_probe_seed=seed
            j,v=old(x,h);s=stats[action]
            f=feature_delta_audit(m,x,h,z)
            for key in ("base_energy_defect","residual_energy_defect","centered_score_displacement"):
                s[key]=max(s[key],f[key])
            s["gate_changes"]+=f["gate_changes"]
            s["states"]+=len(x)
            s["route_changes"]+=int((ids!=j).any(-1).sum())
            s["weight_l1"]+=float((v-w).abs().sum())
            norm=lambda a:a.double().square().sum(-1)
            s["max_norm_error"]=max(s["max_norm_error"],float((norm(z)-norm(y)).abs().max()))
            s["max_displacement_error"]=max(s["max_displacement_error"],
                float((norm(z-x)-norm(y-x)).abs().max()))
        m.route_probe_action=None
        return ids,w
    try:
        m.select_source_experts=capture
        for row in rows:
            x=torch.as_tensor(row.copy(),device=device,dtype=torch.long)[None]
            model(x,student_only=True)
    finally:
        m.select_source_experts=old
        m.route_probe_action,m.route_probe_seed=prior
    return stats

def run(a):
    gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
    root=Path(__file__).resolve().parents[1];src=source_identity(root,a.source_head)
    for p,h in ((a.manifest,a.manifest_sha256),(a.receipt,a.receipt_sha256),
                (a.teacher,a.teacher_sha256),(a.train_ids,a.train_ids_sha256),
                (a.probe_ids,a.probe_ids_sha256)):
        require(file_sha256(p)==h,"source identity")
    require(bool(a.config)==bool(a.config_sha256) and
            (not a.config or file_sha256(a.config)==a.config_sha256),"config identity")
    reg=strict_json(a.manifest.read_bytes());receipt=strict_json(a.receipt.read_bytes())
    require(reg["schema"]=="x369.ordinary-r4.v1" and receipt["identity"]==reg
        and reg["source"]==src and reg["runtime"]==gpu and
        reg["donor_sha256"]==a.teacher_sha256 and reg["config_sha256"]==a.config_sha256
        and reg["train_sha256"]==a.train_ids_sha256 and receipt["release_admitted"] is False
        and receipt["sha256"]==file_sha256(a.delta),"delta binding")
    source=load_source(a.teacher,a.config);model=clone_c2_with_zero_c3_residual(source,reg["geometry"]).to("cuda:0").eval()
    del source
    params=freeze(model);q=torch.load(a.delta,map_location="cpu",weights_only=True)
    require(q["identity"]==reg and q["step"]==receipt["step"] and set(q["weights"])==set(params),"payload identity")
    with torch.no_grad():
        for k,p in params.items():
            v=q["weights"][k];require(v.shape==p.shape and v.dtype==p.dtype and bool(torch.isfinite(v).all()),"weight contract")
            p.copy_(v)
    train=np.load(a.train_ids,allow_pickle=False);rows=np.load(a.probe_ids,allow_pickle=False)
    validate_tokens(train,model,1);validate_tokens(rows,model,1)
    require(not ({tuple(x) for x in train}&{tuple(x) for x in rows}),"probe overlap")
    require(frozen_hash(model)==reg["frozen_sha256"] and
            probe_hash(probe(model,train[:1],"cuda:0"))==q["probe"],"checkpoint replay")
    require(0<=a.layer<len(model.blocks) and 4<=a.null_draws<=16,"scope")
    before=model_digest(model);base=evaluate(model,rows,"cuda:0")
    coherent=evaluate(model,rows,"cuda:0",seed=a.seed,intervene=ACTIONS[0],layer=a.layer)
    nulls=[]
    for seed in range(a.seed,a.seed+a.null_draws):
        nulls.append(dict(seed=seed,local=local_audit(model,rows,a.layer,seed,"cuda:0"),
                          mixed=evaluate(model,rows,"cuda:0",seed=seed,intervene=ACTIONS[1],layer=a.layer),
                          random=evaluate(model,rows,"cuda:0",seed=seed,intervene=ACTIONS[2],layer=a.layer)))
    history=None
    if a.history:
        from scripts.x369_language_fixed_route import observe
        history=observe(model,rows,a.layer,a.seed,"cuda:0")
    stored=None
    if a.stored_sites:
        from scripts.x369_r4_stored_site import capture
        stored=capture(model,rows,a.layer,a.stored_sites,"cuda:0",composite_features)
    require(model_digest(model)==before and source_identity(root,a.source_head)==src,"source mutated")
    result=dict(schema="x369.ordinary-r4-causal.v1",checkpoint_sha256=receipt["sha256"],
        manifest_sha256=a.manifest_sha256,receipt_sha256=a.receipt_sha256,
        probe_sha256=a.probe_ids_sha256,layer=a.layer,baseline=base,coherent=coherent,
        nulls=nulls,fixed_route_history=history,stored_site_replay=stored,probe_is_development=a.probe_ids_sha256==reg["dev_sha256"],
        ideal_composite_metric_owner="x369_r4_composite_exact",
        exact_native_feature_metric_for_r4_certified=False,semantic_action_certified=False,
        training_steps=0,release_admitted=False)
    exclusive_json(a.output,result)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","receipt","delta","teacher","config","train-ids","probe-ids","output"):
        p.add_argument("--"+k,type=Path,required=k!="config")
    for k in ("manifest","receipt","teacher","config","train-ids","probe-ids"):
        p.add_argument("--"+k+"-sha256",required=k!="config")
    p.add_argument("--source-head",required=True)
    p.add_argument("--layer",type=int,required=True)
    p.add_argument("--seed",type=int,default=40100)
    p.add_argument("--null-draws",type=int,default=4)
    p.add_argument("--history",action="store_true")
    p.add_argument("--stored-sites",type=int,choices=range(9),default=0)
    run(p.parse_args())
if __name__=="__main__":main()
