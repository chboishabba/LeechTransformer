"""P0 active geometric LeechGPT configuration, not a replacement model.

Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
DASHI extensions retain the original model, loss, selected expert executor,
checkpoint payload, sampler and optimizer/RNG continuation owner.
Only native gfx803 executes the production command.
"""
import argparse,dataclasses,hashlib,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models.model import LeechGPT,LeechConfig
from scripts.verify_trained_federated_moe import checkpoint_parts,infer_config
from scripts.lila_dense_training_parity import validate_tokens
from scripts.train_lila_dense_gpu_smoke import (
    assert_gpu,train,settings,SCHEMA,_restore_rng,_optimizer_state_compatible,deterministic_indices)
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.x369_dense_corpus_eval import geometry

ROOT=Path(__file__).resolve().parents[1]
SCHEMA_ID="x369.p0-active.v1"

def load_model(path,config=None,*,mmap=False):
    weights,saved=checkpoint_parts(path,mmap=mmap)
    extra=strict_json(config.read_bytes()) if config else {}
    fields=set(LeechConfig.__dataclass_fields__)
    require(set(extra)<=fields,"unknown model config")
    # The non-tensor runtime settings of a checkpoint are not inferable
    # from shapes. Require a full explicit configuration for active use.
    declared={**saved,**extra}
    # Only the new, explicitly default-off residual field is optional
    # for historical complete configurations. Tensor layout stays strict.
    require(fields-{"moe_hyperfabric_residual","attention_mode","moment_feature"}<=set(declared),"active checkpoint requires complete saved/explicit LeechConfig")
    require(all(k not in saved or saved[k]==v for k,v in extra.items()),
            "explicit config contradicts saved configuration")
    cfg=infer_config(weights,saved,config)
    require(cfg.moe_experts>=2 and cfg.moe_route_geometry!="raw",
            "active geometric checkpoint required; no dense/raw fallback")
    m=LeechGPT(cfg)
    if "resonator.alpha" in weights:m.attach_resonator()
    expected=m.state_dict()
    require(set(expected)==set(weights),"strict source layout")
    for k,v in weights.items():
        require(v.dtype==expected[k].dtype and v.shape==expected[k].shape and
                (not v.is_floating_point() or bool(torch.isfinite(v).all())),
                "source tensor type/shape/finite: "+k)
    m.load_state_dict(weights,strict=True)
    return m.eval()

def mode_contract(model,mode):
    require(model.cfg.moe_experts>=2 and all(b.moe is not None for b in model.blocks),
            "actual geometric layers required")
    gates=[None if b.quality_gate is None else float(b.quality_gate.detach()) for b in model.blocks]
    if mode=="student":
        require(model.cfg.moe_guarded_ffn and all(g is not None for g in gates),"student needs guarded source")
    elif mode=="deployed":
        require(all(g is None or 0<g<=1 for g in gates),"deployed branch has zero/invalid gate; no silent dense fallback")
    else:raise ValueError("active mode student or deployed")
    return dict(mode=mode,route_geometry=model.cfg.moe_route_geometry,
        history="shared_e8" if model.cfg.moe_shared_e8_history else "independent",
        gates=gates,forward_kwargs=dict(student_only=mode=="student",use_resonator=False),
        lambda_geo=float(model.cfg.lambda_geo),resonator_active=False,
        hyperfabric_residual=model.cfg.moe_hyperfabric_residual,attention_mode=model.cfg.attention_mode,moment_feature=model.cfg.moment_feature,
        core_contracts=[dict(selection=getattr(getattr(b.moe,"core",b.moe),"router_selection"),
            temperature=getattr(getattr(b.moe,"core",b.moe),"temperature"),
            history_cap=getattr(getattr(b.moe,"core",b.moe),"history_cap")) for b in model.blocks],
        resonance_loss_active=model.cfg.lambda_geo>0)

def initialise(donor,s):
    torch.manual_seed(s["seed"])
    if s["initialization"]=="warm":model=donor
    else:
        require(donor.resonator is None,"fresh initialization of attached resonator unsupported")
        model=LeechGPT(dataclasses.replace(donor.cfg))
        with torch.no_grad():
            for k,v in donor.named_buffers():dict(model.named_buffers())[k].copy_(v)
            # Fixed admission gates are inherited, not fresh learned gates.
            for dst,src in zip(model.blocks,donor.blocks):
                if dst.quality_gate is not None:dst.quality_gate.copy_(src.quality_gate)
    model.cfg.lambda_geo=float(s["lambda_geo"])
    mode=mode_contract(model,s["mode"])
    for name,p in model.named_parameters():
        # Guarded teacher and admission gates are not re-trained by
        # this pilot. Resonator remains attached but explicitly inactive.
        frozen=(name.startswith("resonator.") or name.endswith(".quality_gate") or
                (model.cfg.moe_guarded_ffn and ".ffn." in name))
        if s.get("train_scope","all_active")=="moe_only" and ".moe." not in name:frozen=True
        p.requires_grad_(p.requires_grad and not frozen)
    require(any(p.requires_grad for n,p in model.named_parameters() if ".moe." in n),"no trainable experts")
    return model,mode

def gradient_policy(model):
    counts={};missing=[];active=0
    for n,p in model.named_parameters():
        if not p.requires_grad:
            require(p.grad is None,"frozen gradient "+n);continue
        if p.grad is None:
            require(".moe." in n,"disconnected backbone "+n)
            missing.append(n);continue
        require(bool(torch.isfinite(p.grad).all()),"nonfinite gradient "+n)
        if ".moe." in n:
            layer=n.split(".")[1]
            nz=int(bool((p.grad!=0).any()))
            counts[layer]=counts.get(layer,0)+nz;active+=nz
    require(active>0,"no nonzero active expert-path gradient")
    return dict(nonzero_moe_parameter_tensors=counts,missing_sparse_parameters=missing,
                nonzero_moe_total=active)

def partition_digest(model,kind):
    h=hashlib.sha256()
    for name,p in sorted(model.named_parameters()):
        include=(not p.requires_grad if kind=="frozen" else
                 p.requires_grad and ".moe." in name)
        if not include:continue
        a=p.detach().cpu().contiguous()
        require(bool(torch.isfinite(a).all()),"nonfinite parameter "+name)
        h.update(json.dumps((name,str(a.dtype),list(a.shape))).encode()+b"\\0")
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def admission(s,base):
    require(s["schema"]==SCHEMA_ID and s["initialization"] in ("fresh","warm")
        and s["mode"] in ("student","deployed") and s["use_resonator"] is False
        and s.get("train_scope","all_active") in ("all_active","moe_only"),
        "active registration")
    require(all(type(s[k]) is int and s[k]>0 for k in ("steps","chunk_steps","batch"))
        and type(s["seed"]) is int and s["seed"]>=0
        and all(math.isfinite(s[k]) and s[k]>0 for k in ("learning_rate","grad_clip"))
        and math.isfinite(s["lambda_geo"]) and s["lambda_geo"]>=0,"budget/objective")
    p={}
    for k in ("teacher","tokenizer","train_ids","dev_ids","config"):
        v=s.get(k)
        if k=="config" and v is None:continue
        p[k]=(base/v["path"]).resolve(strict=True)
        require(file_sha256(p[k])==v["sha256"],"input identity "+k)
    if "plato_keys" in s:
        v=s["plato_keys"]
        require(s["initialization"]=="warm" and math.isfinite(v["weight"]) and v["weight"]>0,
                "persistent transfer requires warm recipient and positive objective weight")
        p["plato_keys"]=(base/v["path"]).resolve(strict=True)
        require(file_sha256(p["plato_keys"])==v["sha256"],"train key packet identity")
    require(s["train_ids"]["sha256"]!=s["dev_ids"]["sha256"],"same training and development bytes")
    return p

def validate_data(model,p,s,*,prior_validation=None,validation_out=None):
    """Memory-map source rows; exact isolation, no hash collision assumption.
    A previous registered validation may be reused ONLY by a caller that
    has just independently rehashed the actual input assets and matched
    the original registered spec/source. No cached asset hash shortcut.
    """
    import sentencepiece as spm
    tok=spm.SentencePieceProcessor(model_file=str(p["tokenizer"]))
    require(tok.get_piece_size()==model.cfg.vocab_size,"tokenizer vocab")
    tr=np.load(p["train_ids"],mmap_mode="r",allow_pickle=False)
    dev=np.load(p["dev_ids"],mmap_mode="r",allow_pickle=False)
    require(all(x.ndim==2 and np.issubdtype(x.dtype,np.integer)
        and 2<=x.shape[1]<=model.cfg.block_size for x in (tr,dev))
        and len(tr)>=s["batch"] and len(dev)>=1 and tr.shape[1]==dev.shape[1],
        "checkpoint-compatible token row shape")
    witness=dict(schema="x369.exact-window-validation.v1",
        assets={k:s[k]["sha256"] for k in ("train_ids","dev_ids","tokenizer")},
        train_shape=list(tr.shape),dev_shape=list(dev.shape),train_dtype=str(tr.dtype),
        dev_dtype=str(dev.dtype),batch=s["batch"],vocab=model.cfg.vocab_size,
        block_size=model.cfg.block_size,exact_window_isolation=True)
    if prior_validation is None:
        # Bounded temporary validation arrays; exact byte comparisons in
        # a canonical int64 chart after original token-range validation.
        for x in (tr,dev):
            for i in range(0,len(x),4096):validate_tokens(x[i:i+4096],model,1)
        small,big=(dev,tr) if len(dev)<=len(tr) else (tr,dev)
        bank={np.asarray(row,dtype=np.int64).tobytes() for row in small}
        require(not any(np.asarray(row,dtype=np.int64).tobytes() in bank for row in big),
            "exact window isolation")
    else:require(prior_validation==witness,"registered data-validation identity")
    if validation_out is not None:validation_out.update(witness)
    return tr,dev,tok

def schedule(s):
    return list(range(s["chunk_steps"],s["steps"],s["chunk_steps"]))+[s["steps"]]

def read_chain(d,s,identity):
    prev=0;last=None;gap=False
    for t in schedule(s):
        cp=d/f"dense_step_{t:06d}.pt";rp=d/f"receipt_{t:06d}.json"
        if not rp.exists():
            require(not cp.exists(),"orphan checkpoint; preserve and inspect")
            gap=True;continue
        require(not gap and cp.exists(),"noncontiguous checkpoint chain")
        q=strict_json(rp.read_bytes())
        require(q["settings"]==identity and q["start_step"]==prev and q["end_step"]==t
                and q["checkpoints_written"][-1]["sha256"]==file_sha256(cp)
                and q["release_admitted"] is False and q["active_moe_updated"] is True
                and q["active_moe_before_sha256"]!=q["active_moe_after_sha256"]
                and (last is None or (q["frozen_parameters_sha256"]==last["frozen_parameters_sha256"]
                     and q["active_moe_before_sha256"]==last["active_moe_after_sha256"]
                     and q["trace"][:prev]==last["trace"])),"receipt identity")
        prev=t;last=q
    return prev,last

@torch.no_grad()
def evaluate(model,rows,batch,kwargs,device):
    model.eval();loss=0.;n=0;correct=0
    for i in range(0,len(rows),batch):
        x=torch.as_tensor(rows[i:i+batch].copy(),device=device,dtype=torch.long)
        y=model(x[:,:-1].contiguous(),**kwargs)[0];target=x[:,1:]
        require(bool(torch.isfinite(y).all()),"nonfinite evaluation")
        loss+=float(F.cross_entropy(y.flatten(0,1),target.flatten(),reduction="sum"))
        correct+=int((y.argmax(-1)==target).sum());n+=target.numel()
    # Separate bounded observation of actual route outputs and layer states.
    layers={};routes={};hooks=[]
    def observe_layer(i):
        def hook(_m,_args,out):layers[str(i)]=geometry(out[0])
        return hook
    def observe_route(i):
        def hook(m,_args,out):
            y,h,ids,signs,w=out
            require(bool(torch.isfinite(h).all() and torch.isfinite(w).all()),"nonfinite history/route")
            routes[str(i)]=dict(counts=torch.bincount(ids.detach().cpu().flatten(),
                minlength=m.num_experts).tolist(),mean_selected_weight=float(w.mean()),
                mean_entropy=float(-(w*w.clamp_min(1e-30).log()).sum(-1).mean()),
                signs={str(k):int((signs==k).sum()) for k in (-1,0,1)},
                history_norm=float(h.float().norm()),output_norm=float(y.float().norm()))
        return hook
    try:
        for i,b in enumerate(model.blocks):
            hooks.append(b.register_forward_hook(observe_layer(i)))
            hooks.append(b.moe.register_forward_hook(observe_route(i)))
        x=torch.as_tensor(rows[:1,:min(16,rows.shape[1])].copy(),device=device,dtype=torch.long)
        out=model(x,**kwargs)
        resonance=float(1-model.resonance_loss_fn(out[1]))
    finally:
        for h in hooks:h.remove()
    require(len(routes)==len(model.blocks),"active route observations missing")
    return dict(ce_nats=loss/n,perplexity=math.exp(loss/n),target_tokens=n,top1_correct=correct,
        layer_probes=layers,route_probes=routes,resonance=resonance,
        probe_rows=1,probe_tokens=min(16,rows.shape[1]),learned_task_phase_certified=False)

@torch.no_grad()
def generate(model,tok,prompt,budget,kwargs,device):
    require(type(budget) is int and 0<budget<model.cfg.block_size,"token budget")
    ids=list(tok.encode(prompt)) or [tok.bos_id()]
    require(all(0<=i<model.cfg.vocab_size for i in ids),"prompt token IDs")
    keep=model.cfg.block_size-budget;context=ids[-keep:];out=[];stop="budget"
    model.eval()
    for _ in range(budget):
        x=torch.tensor([context+out],device=device,dtype=torch.long)
        logits=model(x,**kwargs)[0][0,-1]
        require(bool(torch.isfinite(logits).all()),"nonfinite generation")
        v=int(logits.argmax())
        if v==tok.eos_id():stop="eos";break
        out.append(v)
    return dict(text=tok.decode(out),ids=out,stop=stop,dropped_prompt_tokens=len(ids)-len(context),
                recurrence="full prefix recomputed; no unsynchronized KV/history cache")

def run(a):
    s=strict_json(a.spec.read_bytes());p=admission(s,a.spec.resolve().parent)
    src=source_identity(ROOT,s["source_head"])
    gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
    require(str(gpu["architecture"]).startswith("gfx803"),"native device")
    donor=load_model(p["teacher"],p.get("config"));model,mode=initialise(donor,s);del donor
    tr,dev,tok=validate_data(model,p,s)
    key_objective=None
    if "plato_keys" in p:
        from scripts.x369_plato_persistent import KeyObjective
        packet=torch.load(p["plato_keys"],map_location="cpu",weights_only=True)
        source=packet["recipient_source"]
        require(source["kind"]=="lila" and source["mode"]==s["mode"]
            and source["checkpoint"]["sha256"]==s["teacher"]["sha256"]
            and source["tokenizer"]["sha256"]==s["tokenizer"]["sha256"]
            and (source.get("config") or {}).get("sha256")==(s.get("config") or {}).get("sha256"),
            "key recipient source identity")
        layer=packet["recipient_layer"]
        require(type(layer) is int and 0<=layer<len(model.blocks),"key layer")
        key_objective=KeyObjective(packet,tr,model.blocks[layer],s["plato_keys"]["weight"])
        require(all(v["key"].shape==(model.cfg.d_model,) for v in packet["records"]),"key width")
        del packet
    trainable=[n for n,v in model.named_parameters() if v.requires_grad]
    a.batch=s["batch"];a.steps=s["steps"];a.save_every=s["chunk_steps"];a.seed=s["seed"]
    a.learning_rate=s["learning_rate"];a.grad_clip=s["grad_clip"]
    a.run_settings=settings(a,s["teacher"]["sha256"],s["train_ids"]["sha256"],
                            (s.get("config") or {}).get("sha256"))
    a.run_settings.update(kind=SCHEMA_ID,registration=s,source=src,runtime=gpu,
        train_scope=s.get("train_scope","all_active"),
        execution=mode,initial_model_sha256=model_digest(model),trainable=trainable,
        artifact_role="P0 active geometric LeechGPT; no quality promotion",
        objective="original next-token CE + explicit resonance loss",
        optimizer_policy="reset on first step; restore thereafter",heldout_selection=False)
    if key_objective is not None:
        a.run_settings.update(objective="original objective + transported same-prefix keys",
                              key_coverage=key_objective.coverage)
    kwargs=mode["forward_kwargs"];d=a.output.resolve();a.output_dir=d/"training"
    if a.action=="preflight":
        model.to("cuda:0").eval()
        x=torch.as_tensor(tr[:1,:min(8,tr.shape[1])].copy(),device="cuda:0",dtype=torch.long)
        with torch.no_grad():out=model(x,return_expert_histories=True,**kwargs)
        require(bool(torch.isfinite(out[0]).all()) and len(out[4])==len(model.blocks)
                and all(bool(torch.isfinite(h).all()) for h in out[4]),"native preflight")
        print(json.dumps(dict(status="preflight_pass",execution=mode,gpu=gpu,
            train_rows=len(tr),dev_rows=len(dev),trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
            native_forward=True,native_backward=False,tokenizer_identity="operator pinned")))
        return
    d.mkdir(parents=True,exist_ok=True);mp=d/"p0-registration.json"
    reg=dict(spec=s,settings=a.run_settings,schedule=schedule(s))
    if mp.exists():require(strict_json(mp.read_bytes())==reg,"registration changed")
    else:
        require(a.action in ("train","eval") and not any(d.iterdir()),"register empty output via train or initial eval")
        exclusive_json(mp,reg)
    step,last=read_chain(a.output_dir,s,a.run_settings)
    if a.action=="status":
        print(json.dumps(dict(step=step,target=s["steps"],execution=mode,trace=[] if last is None else last["trace"])))
        return
    if a.action=="train" and step==s["steps"]:
        print(json.dumps(dict(status="complete",step=step)));return
    model.to("cuda:0");previous=None
    if step:
        cp=a.output_dir/f"dense_step_{step:06d}.pt";sha=file_sha256(cp)
        previous=torch.load(cp,map_location="cpu",weights_only=True)
        require(previous["schema_version"]==SCHEMA and previous["step"]==step
            and previous["settings"]==a.run_settings and previous["config"]==dataclasses.asdict(model.cfg)
            and previous["trace"]==last["trace"],"resume payload identity")
        model.load_state_dict(previous["model_state_dict"],strict=True)
        require(mode_contract(model,s["mode"])==mode,"active execution contract changed")
        require(partition_digest(model,"frozen")==last["frozen_parameters_sha256"] and
                partition_digest(model,"moe")==last["active_moe_after_sha256"],"resume parameter partitions")
        require(len(previous["trace"])==step and all(v["step"]==i+1 and
            v["row_indices"]==deterministic_indices(len(tr),s["batch"],i+1,s["seed"])
            for i,v in enumerate(previous["trace"])),"resume sampling cursor")
    if a.action=="train":
        opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=a.learning_rate)
        if previous is not None:_optimizer_state_compatible(opt,previous["optimizer_state_dict"]);_restore_rng(previous["rng_state"])
        else:
            torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);np.random.seed(a.seed);random.seed(a.seed)
        a.stop_after=next(t for t in schedule(s) if t>step)
        frozen_before=partition_digest(model,"frozen");moe_before=partition_digest(model,"moe")
        result=train(model,tr,a,optimizer=opt,previous=previous,device="cuda:0",
             forward_kwargs=kwargs,gradient_policy=gradient_policy,objective=key_objective,
             progress=lambda v:print(json.dumps(dict(step=v["step"],target=a.steps,
                ce=v["train_loss_nats"],perplexity=math.exp(v["train_loss_nats"]),
                tokens_per_second=v["train_tokens_per_second"],peak_bytes=v["gpu_peak_allocated_bytes"],
                active_gradients=v["gradient_coverage"]["nonzero_moe_total"],
                teacher_geometry=v.get("teacher_geometry"))),flush=True))
        require(source_identity(ROOT,s["source_head"])==src and admission(s,a.spec.resolve().parent)==p
                and mode_contract(model,s["mode"])==mode,"source/execution changed")
        frozen_after=partition_digest(model,"frozen");moe_after=partition_digest(model,"moe")
        require(frozen_before==frozen_after,"frozen source parameter changed")
        require(moe_before!=moe_after,"no actual active MoE parameter update")
        require(all(bool(torch.isfinite(v).all()) for v in model.parameters()),"nonfinite trained weights")
        result.update(release_admitted=False,heldout_selection=False,
            frozen_parameters_sha256=frozen_after,active_moe_before_sha256=moe_before,
            active_moe_after_sha256=moe_after,active_moe_updated=True)
        exclusive_json(a.output_dir/f"receipt_{a.stop_after:06d}.json",result)
        elapsed=sum(v["train_step_seconds"] for v in result["trace"])
        print(json.dumps(dict(status="complete" if a.stop_after==a.steps else "in_progress",
             step=a.stop_after,target=a.steps,estimated_remaining_train_seconds=elapsed/a.stop_after*(a.steps-a.stop_after),
             estimate_excludes_io_and_evaluation=True,resume_verified=step>0)))
    else:
        require(step>0 or a.action=="eval","no trained checkpoint")
        del previous
        if step==0:sha=None
        if a.action=="eval":
            out=d/f"development_{step:06d}.json"
            if not out.exists():
                q=evaluate(model,dev,s["batch"],kwargs,"cuda:0")
                q.update(schema="x369.p0-active-eval.v1",checkpoint_sha256=sha,step=step,
                    initial_model_sha256=a.run_settings["initial_model_sha256"],
                    execution=mode,ids_sha256=s["dev_ids"]["sha256"],release_admitted=False)
                require(source_identity(ROOT,s["source_head"])==src and admission(s,a.spec.resolve().parent)==p,
                        "source changed")
                exclusive_json(out,q)
            q=strict_json(out.read_bytes())
            require(q["checkpoint_sha256"]==sha and q["ids_sha256"]==s["dev_ids"]["sha256"]
                and q["execution"]==mode and q["step"]==step
                and q["initial_model_sha256"]==a.run_settings["initial_model_sha256"],"eval identity")
            print(json.dumps(dict(step=step,development_ce=q["ce_nats"],development_perplexity=q["perplexity"],
                top1=q["top1_correct"]/q["target_tokens"],geometry_receipt=str(out))))
        elif a.action=="generate":
            require(a.prompt is not None,"prompt required")
            torch.cuda.synchronize();tic=time.perf_counter()
            q=generate(model,tok,a.prompt,a.max_tokens,kwargs,"cuda:0")
            torch.cuda.synchronize();q.update(seconds=time.perf_counter()-tic,checkpoint_sha256=sha,execution=mode)
            require(source_identity(ROOT,s["source_head"])==src and admission(s,a.spec.resolve().parent)==p,"source changed")
            print(json.dumps(q,ensure_ascii=False))
        else:raise ValueError("unknown action")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("preflight","train","eval","generate","status"))
    p.add_argument("--spec",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prompt");p.add_argument("--max-tokens",type=int,default=16)
    run(p.parse_args())
if __name__=="__main__":main()
