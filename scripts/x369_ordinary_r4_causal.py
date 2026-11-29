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
def local_audit(model,rows,layer,seed,device):
    m=model.blocks[layer].moe;old=m.select_source_experts
    prior=(getattr(m,"route_probe_action",None),getattr(m,"route_probe_seed",41))
    stats={k:dict(states=0,route_changes=0,weight_l1=0.,max_norm_error=0.,
                  max_displacement_error=0.) for k in ACTIONS}
    def capture(x,h):
        m.route_probe_action=None
        ids,w=old(x,h)
        y=rotate3(x)
        candidates=(y,matched_mixed_orientation_c3_x(x,seed=seed),
                    matched_displacement_random_x(x,seed=seed))
        for action,z in zip(ACTIONS,candidates):
            m.route_probe_action=action;m.route_probe_seed=seed
            j,v=old(x,h);s=stats[action]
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
    require(model_digest(model)==before and source_identity(root,a.source_head)==src,"source mutated")
    result=dict(schema="x369.ordinary-r4-causal.v1",checkpoint_sha256=receipt["sha256"],
        manifest_sha256=a.manifest_sha256,receipt_sha256=a.receipt_sha256,
        probe_sha256=a.probe_ids_sha256,layer=a.layer,baseline=base,coherent=coherent,
        nulls=nulls,fixed_route_history=history,probe_is_development=a.probe_ids_sha256==reg["dev_sha256"],
        exact_feature_metric_for_r4_certified=False,semantic_action_certified=False,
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
    run(p.parse_args())
if __name__=="__main__":main()
