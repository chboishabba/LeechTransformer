"""Paired and independent interaction supervision on the SAME unified model.
Original Leech-LILA Kornienko; Sophontic paired perturbation methodology
separately attributed; DASHI non-antipode and trialectic owners reused.
Dataset declares labels and action evidence; byte admission is not truth.
"""
import math
from pathlib import Path
import torch
from torch.nn import functional as F
from models.paired_intervention_geometry_loss import paired_training_objective,ACTION_LABELS
from scripts.x369_corpus_admission import require,strict_json,digest
from scripts.x369_geometric_learning import forward,kwargs
from scripts.x369_adaptive_forward import adaptive_step,adaptive_parameter

def admit_pair_data(spec,base,model):
    cfg=spec.get("paired_training")
    if cfg is None:return None
    require(set(cfg)=={"path","sha256","weight","geometry_weight"} and
        all(type(cfg[k]) in (int,float) and math.isfinite(cfg[k]) for k in ("weight","geometry_weight"))
        and cfg["weight"]>0 and cfg["geometry_weight"]>=0,"paired configuration")
    path=(Path(base)/cfg["path"]).resolve(strict=True);raw=path.read_bytes()
    require(digest(raw)==cfg["sha256"],"paired manifest bytes")
    m=strict_json(raw)
    require(set(m)=={"schema","tokenizer_sha256","cases"} and m["schema"]=="x369.paired.v1"
        and m["tokenizer_sha256"]==spec["tokenizer"]["sha256"] and isinstance(m["cases"],list),"paired schema/tokenizer")
    rows={k:[] for k in ("train","development","heldout")};ids=set();groups={};prompts={};evidence={}
    def text(v):return isinstance(v,str) and bool(v.strip())
    def member(v,split):
        require(isinstance(v,dict) and set(v)=={"ids","target","evidence_ref"} and text(v["evidence_ref"])
            and isinstance(v["ids"],list) and 0<len(v["ids"])<=model.cfg.block_size
            and all(type(i) is int and 0<=i<model.cfg.vocab_size for i in v["ids"]+[v["target"]]),"independent target and token bounds")
        require(prompts.setdefault(tuple(v["ids"]),split)==split
            and evidence.setdefault(v["evidence_ref"],split)==split,"paired prompt/evidence split leakage")
    for q in m["cases"]:
        require(isinstance(q,dict) and set(q)=={"id","group","split","before","after","interaction","action","action_evidence_ref"}
            and text(q["id"]) and text(q["group"]) and q["split"] in rows
            and q["id"] not in ids and q["action"] in ACTION_LABELS,"paired case")
        split=q["split"];ids.add(q["id"])
        require(groups.setdefault(q["group"],split)==split,"paired group split leakage")
        for k in ("before","after"):member(q[k],split)
        if q["interaction"] is not None:
            member(q["interaction"],split)
            require(q["interaction"]["evidence_ref"] not in (q["before"]["evidence_ref"],q["after"]["evidence_ref"]),
                "independent interaction evidence required")
        ref=q["action_evidence_ref"]
        if q["action"]=="none":require(ref is None,"unknown action stays unknown")
        else:require(text(ref) and evidence.setdefault(ref,split)==split,"licensed action evidence")
        rows[split].append(q)
    require(rows["train"] and rows["development"],"nonempty paired train/development")
    return dict(config=cfg,rows=rows,path=path,sha256=cfg["sha256"])

def check_pair_bytes(data):
    if data is not None:require(digest(data["path"].read_bytes())==data["sha256"],"paired data changed")

def observe(model,member):
    dev=next(model.parameters()).device
    x=torch.tensor([member["ids"]],dtype=torch.long,device=dev)
    z,h,*_=model(x,**kwargs(model))
    y=torch.tensor([member["target"]],dtype=torch.long,device=dev)
    return z[:,-1],h[:,-1],y

@torch.no_grad()
def paired_value(model,case,geometry_weight):
    a,x,u=observe(model,case["before"]);b,y,v=observe(model,case["after"])
    p=paired_training_objective(a,b,u,v,x,y,known_actions=[case["action"]],geometry_weight=geometry_weight)
    loss=p["loss"];ce=p["paired_cross_entropy"];correct=int((a.argmax(-1)==u).sum())+int((b.argmax(-1)==v).sum())
    face=case["interaction"];face_ce=None;face_correct=None
    if face is not None:
        z,_,t=observe(model,face);f=F.cross_entropy(z,t)
        # Independent third target, equal CE weight per supplied target.
        loss=(2*ce+f)/3+geometry_weight*p["licensed_action_loss"]
        face_ce=float(f);face_correct=int((z.argmax(-1)==t).sum())
    return loss,dict(paired_ce=float(ce),paired_correct=correct,interaction_ce=face_ce,
        interaction_correct=face_correct,licensed_action_loss=float(p["licensed_action_loss"]),
        licensed_action_count=p["licensed_action_count"],target_tokens=2+int(face is not None))

@torch.no_grad()
def paired_step(model,problem,data,visit,sigma):
    # Absolute visit chooses one reviewed case and parameter family.
    cases=data["rows"]["train"];_,_,cycle,families=adaptive_parameter(model,visit)
    case=cases[(cycle+visit%families)%len(cases)];cfg=data["config"]
    def objective():
        base,ce,n=forward(model,problem)
        value,details=paired_value(model,case,cfg["geometry_weight"])
        return base+cfg["weight"]*value,ce,n+details["target_tokens"],details
    q=adaptive_step(model,problem,visit,sigma,objective=objective)
    q.update(paired_case=case["id"],paired_group=case["group"],paired_manifest_sha256=data["sha256"],
        paired_action=case["action"],interaction_independent=case["interaction"] is not None,
        language_target_tokens=q["target_tokens"]-q["objective_components_before"]["target_tokens"],
        model_forward_calls=q["full_source_calls"]*(3+int(case["interaction"] is not None)),
        objective_is_joint=True)
    return q
