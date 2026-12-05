"""Ordinary-corpus R4 route architecture pilot, separate from original R1/R4.
Original Leech-LILA: Anatolii Kornienko; DASHI extension.
Only residual score parameters train. Source model and data remain immutable.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models.model import LeechGPT
from models.x369_fair_c3_residual import R4_GEOMETRIES,clone_c2_with_zero_c3_residual
from scripts.verify_trained_federated_moe import checkpoint_parts,infer_config
from scripts.train_lila_dense_gpu_smoke import (assert_gpu,deterministic_indices,
    to_cpu_tree,same_tree,atomic_torch,_optimizer_state_compatible)
from scripts.lila_dense_training_parity import validate_tokens
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.run_x369_r4_three_arm_source_maxcut import source_mixed_mask_diversity_capture

def load_source(path,config):
    weights,info=checkpoint_parts(path)
    cfg=infer_config(weights,info,config)
    require(cfg.moe_route_geometry=="c2_invariant" and cfg.moe_guarded_ffn
            and not cfg.moe_shared_e8_history and cfg.moe_experts>=2,"original guarded C2 donor")
    m=LeechGPT(cfg).eval();m.load_state_dict(weights,strict=True)
    return m

def residuals(model):
    return {f"blocks.{i}.moe.c3_residual_weight":b.moe.c3_residual_weight
            for i,b in enumerate(model.blocks)}

def freeze(model):
    p=residuals(model)
    for x in model.parameters():x.requires_grad_(False)
    for x in p.values():x.requires_grad_(True)
    return p

def frozen_hash(model):
    h=hashlib.sha256();keys=set(residuals(model))
    for k,v in sorted(model.state_dict().items()):
        if k in keys:continue
        x=v.detach().cpu().contiguous()
        h.update(json.dumps([k,str(x.dtype),list(x.shape)]).encode()+b"\0")
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def probe(model,ids,device):
    out=model.eval()(torch.as_tensor(ids.copy(),device=device,dtype=torch.long),
                      student_only=True,return_expert_histories=True)
    return [v.detach().cpu().clone() for v in (out[0],out[1],*out[4])]

def probe_hash(values):
    h=hashlib.sha256()
    for x in values:
        a=x.contiguous()
        h.update(json.dumps([str(a.dtype),list(a.shape)]).encode()+b"\0")
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

@torch.no_grad()
def evaluate(model,rows,device,seed=41,intervene=False,layer=None):
    """Whole-window CE and actual routing; native forward, no label action."""
    ce=0.;n=0;per_row=[];counts=[torch.zeros(model.cfg.moe_experts,dtype=torch.long) for _ in model.blocks]
    actions=[]
    originals=[]
    for i,b in enumerate(model.blocks):
        m=b.moe;original=m.select_source_experts
        def capture(x,h,*,old=original,j=i):
            ids,w=old(x,h)
            counts[j]+=torch.bincount(ids.detach().cpu().flatten(),minlength=len(counts[j]))
            return ids,w
        originals.append((m,original,getattr(m,"route_probe_action",None),getattr(m,"route_probe_seed",41)))
        m.select_source_experts=capture
    try:
        for i,(m,_,_,_) in enumerate(originals):
            m.route_probe_action=(intervene or None) if layer is None or i==layer else None
            m.route_probe_seed=seed
        for row in rows:
            x=torch.as_tensor(row.copy(),device=device,dtype=torch.long)[None]
            logits=model(x,student_only=True)[0][:,:-1]
            require(bool(torch.isfinite(logits).all()),"nonfinite eval")
            row_loss=float(F.cross_entropy(logits.flatten(0,1),x[:,1:].flatten(),reduction="sum"))
            ce+=row_loss;n+=x.shape[1]-1
            per_row.append(row_loss/(x.shape[1]-1))
    finally:
        for m,fn,action,old_seed in originals:
            m.select_source_experts=fn;m.route_probe_action=action;m.route_probe_seed=old_seed
    return dict(ce_nats=ce/n,target_tokens=n,per_row_ce_nats=per_row,
                route_counts=[c.tolist() for c in counts])

def run(a):
    require(a.steps>0 and a.chunk_steps>0 and a.lr>0 and a.clip>0,"budget")
    gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
    require(str(gpu["architecture"]).startswith("gfx803"),"native device")
    for p,h in ((a.teacher,a.teacher_sha256),(a.train_ids,a.train_ids_sha256),
                (a.dev_ids,a.dev_ids_sha256)):
        require(file_sha256(p)==h,"input identity")
    require(bool(a.config)==bool(a.config_sha256) and
            (not a.config or file_sha256(a.config)==a.config_sha256),"config identity")
    root=Path(__file__).resolve().parents[1];src=source_identity(root,a.source_head)
    source=load_source(a.teacher,a.config);donor=model_digest(source)
    train=np.load(a.train_ids,allow_pickle=False);dev=np.load(a.dev_ids,allow_pickle=False)
    validate_tokens(train,source,1);validate_tokens(dev,source,1)
    require(train.shape[1]==dev.shape[1] and not
            ({tuple(x) for x in train}&{tuple(x) for x in dev}),"train/dev exact overlap")
    # One model on GPU at a time; actual full logits/hidden/history parity.
    base=probe(source.to("cuda:0"),train[:1],"cuda:0");source.cpu()
    model=clone_c2_with_zero_c3_residual(source,a.geometry).to("cuda:0").eval()
    other=probe(model,train[:1],"cuda:0")
    require(len(base)==len(other) and all(torch.equal(x,y) for x,y in zip(base,other)),
            "initial same-function mismatch")
    initial_probe=probe_hash(base);del base,other
    params=freeze(model);fixed=frozen_hash(model)
    opt=torch.optim.AdamW(list(params.values()),lr=a.lr,weight_decay=0.)
    schedule=list(range(a.chunk_steps,a.steps,a.chunk_steps))+[a.steps]
    reg=dict(schema="x369.ordinary-r4.v1",source=src,runtime=gpu,donor_sha256=a.teacher_sha256,
        config_sha256=a.config_sha256,train_sha256=a.train_ids_sha256,dev_sha256=a.dev_ids_sha256,
        geometry=a.geometry,seed=a.seed,schedule=schedule,lr=a.lr,clip=a.clip,
        initial_probe_sha256=initial_probe,frozen_sha256=fixed,
        parameter_count=sum(p.numel() for p in params.values()),optimizer="AdamW reset",
        historical_donor_corpus_independence_verified=False,release_admitted=False)
    d=a.output;d.mkdir(parents=True,exist_ok=True);mp=d/"manifest.json"
    if mp.exists():require(strict_json(mp.read_bytes())==reg,"registration changed")
    else:exclusive_json(mp,reg)
    start=0;trace=[];gap=False
    for t in schedule:
        rp=d/f"receipt_{t:06d}.json";cp=d/f"delta_{t:06d}.pt"
        if not rp.exists():
            require(not cp.exists(),"orphan delta");gap=True;continue
        require(not gap and cp.exists(),"missing/noncontiguous receipt")
        r=strict_json(rp.read_bytes())
        require(r["identity"]==reg and r["start_step"]==start and r["step"]==t
                and r["sha256"]==file_sha256(cp),"receipt mismatch")
        start=t
    if start==a.steps:return dict(status="complete",step=start)
    if start:
        q=torch.load(d/f"delta_{start:06d}.pt",map_location="cpu",weights_only=True)
        require(q["identity"]==reg and q["step"]==start and set(q["weights"])==set(params),"delta identity")
        with torch.no_grad():
            for k,p in params.items():
                v=q["weights"][k];require(v.shape==p.shape and v.dtype==p.dtype,"delta type")
                p.copy_(v)
        _optimizer_state_compatible(opt,q["optimizer"])
        require(probe_hash(probe(model,train[:1],"cuda:0"))==q["probe"],"resumed trace mismatch")
        trace=q["trace"];del q
    else:
        # Measure sample-dependence of the corrected null on actual train states.
        if a.geometry=="c2_c3_mixed_null_residual":
            with source_mixed_mask_diversity_capture(model) as obs:
                evaluate(model,train[:min(2,len(train))],"cuda:0")
            require(any(s["changed"] is not None and bool(s["changed"]) for s in obs),
                    "dynamic mixed null not observed on initial training probe")
    require(len(trace)==start and all(v["step"]==j+1 and
            v["row"]==deterministic_indices(len(train),1,j+1,a.seed)[0]
            for j,v in enumerate(trace)),"resume data cursor")
    end=next(t for t in schedule if t>start)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tic=time.perf_counter()
    for t in range(start+1,end+1):
        ix=deterministic_indices(len(train),1,t,a.seed)[0]
        x=torch.as_tensor(train[ix:ix+1].copy(),device="cuda:0",dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        y=model(x,student_only=True)[0][:,:-1]
        loss=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten())
        require(bool(torch.isfinite(loss)),"nonfinite loss")
        loss.backward()
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params.values()),"invalid residual gradient")
        torch.nn.utils.clip_grad_norm_(list(params.values()),a.clip,error_if_nonfinite=True);opt.step()
        trace.append(dict(step=t,row=ix,ce=float(loss.detach()),target_tokens=x.shape[1]-1))
    torch.cuda.synchronize();elapsed=time.perf_counter()-tic
    peak=torch.cuda.max_memory_allocated()
    require(frozen_hash(model)==fixed and model_digest(source)==donor and
            source_identity(root,a.source_head)==src,"frozen source changed")
    score=evaluate(model,dev,"cuda:0")
    payload=dict(identity=reg,step=end,weights=to_cpu_tree(params),optimizer=to_cpu_tree(opt.state_dict()),
                 probe=probe_hash(probe(model,train[:1],"cuda:0")),trace=trace)
    cp=d/f"delta_{end:06d}.pt";require(not cp.exists(),"existing delta")
    atomic_torch(cp,payload)
    require(same_tree(torch.load(cp,map_location="cpu",weights_only=True),payload),"delta reload")
    for path,h in ((a.teacher,a.teacher_sha256),(a.train_ids,a.train_ids_sha256),(a.dev_ids,a.dev_ids_sha256)):
        require(file_sha256(path)==h,"input changed")
    require(not a.config or file_sha256(a.config)==a.config_sha256,"config changed")
    exclusive_json(d/f"receipt_{end:06d}.json",dict(identity=reg,start_step=start,step=end,
        sha256=file_sha256(cp),development=score,train_seconds=elapsed,
        chunk_trace=trace[start:end],
        peak_allocated_bytes=peak,release_admitted=False))
    return dict(status="complete" if end==a.steps else "in_progress",step=end)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("teacher","config","train-ids","dev-ids","output"):
        p.add_argument("--"+k,type=Path,required=k!="config")
    for k in ("teacher","config","train-ids","dev-ids"):
        p.add_argument("--"+k+"-sha256",required=k!="config")
    p.add_argument("--source-head",required=True)
    p.add_argument("--geometry",choices=R4_GEOMETRIES,required=True)
    for k,v in (("seed",41),("steps",200),("chunk-steps",10)):
        p.add_argument("--"+k,type=int,default=v)
    for k,v in (("lr",1e-4),("clip",1.)):
        p.add_argument("--"+k,type=float,default=v)
    print(json.dumps(run(p.parse_args())))
if __name__=="__main__":main()
