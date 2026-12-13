"""P0 integrated C3 warm learner: AR/block objective, geometric/no-AD or
AdamW control, native inference and local expert federation.

Use a NEW registration and output directory. Old accepted AR runs are
never rewritten. Original Leech-LILA Kornienko, DASHI extensions.
"""
import argparse,dataclasses,json,math,time
from pathlib import Path
import numpy as np
import torch
from scripts.x369_p0_active import load_model,initialise,admission,validate_data,generate as ar_generate
from scripts.x369_corpus_admission import require,strict_json,canonical_trace,trace_equal
from scripts.x369_stage_trace import enabled,mark,span,step_scope
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.train_lila_dense_gpu_smoke import (assert_gpu,deterministic_indices,atomic_torch,
    to_cpu_tree,_optimizer_state_compatible,_capture_rng,_restore_rng)
from scripts.x369_p0_learner import run_lock
from scripts.run_x369_ordered_campaign import exclusive_json
from models.x369_fair_c3_residual import clone_c2_with_zero_c3_residual
from scripts.x369_geometric_learning import task,forward,geometric_step,refine,kwargs,prefix_state,suffix_hidden

ROOT=Path(__file__).resolve().parents[1]
SCHEMA="x369.geometric-p0.v1"

@torch.no_grad()
def transplant(donor,geometry,probe,device):
    if donor.cfg.moe_route_geometry==geometry:return donor,dict(transplant=False)
    require(donor.cfg.moe_route_geometry=="c2_invariant" and geometry=="c2_c3_residual",
            "only original C2 -> coherent C3 exact transplant; other changes require a separate weld")
    new=clone_c2_with_zero_c3_residual(donor,geometry).eval()
    def observe(m):
        m.to(device)
        try:
            q=m(probe.to(device),return_expert_histories=True,**kwargs(m))
            return [q[0].cpu(),q[1].cpu()]+[x.cpu() for x in q[4]]
        finally:m.to("cpu")
    a=observe(donor);b=observe(new)
    require(len(a)==len(b) and all(torch.equal(x,y) for x,y in zip(a,b)),
            "native initial C3 same-function probe failed")
    return new,dict(transplant=True,exact_probe=True,probe_shape=list(probe.shape),
        learned_c3_residual_at_initialisation=False)

def segment_start(reg):
    return reg.get("continuation",{}).get("step",0)

def segment_schedule(start,stop,chunk):
    require(type(start) is int and type(stop) is int and type(chunk) is int
            and 0<=start<stop and chunk>0,"segment horizon")
    return list(range(start+chunk,stop,chunk))+[stop]

def chain(root,reg,metrics=None):
    from scripts.x369_checkpoint_retention import policy,validate_marker
    retention=policy(reg)
    tic=time.perf_counter();hashed=trace_entries=visits=retired=0
    registration_sha=file_sha256(root/"registration.json")
    prev=segment_start(reg);last=None;gap=False
    for t in reg["schedule"]:
        cp=root/f"step_{t:06d}.pt";rp=root/f"receipt_{t:06d}.json"
        marker=root/f"retired_{t:06d}.json"
        if not rp.exists():
            require(not cp.exists() and not marker.exists(),"orphan checkpoint: preserve and inspect")
            gap=True;continue
        require(not gap,"noncontiguous checkpoint chain")
        q=strict_json(rp.read_bytes())
        marked=validate_marker(root,reg,t,registration_sha,file_sha256,strict_json)
        require(cp.is_file() or marked,"missing unretired checkpoint")
        if cp.is_file():
            hashed+=cp.stat().st_size;visits+=1
            require(q["checkpoint_sha256"]==file_sha256(cp),"checkpoint byte identity")
        else:retired+=1
        trace_entries+=len(q["trace"])
        require(q["registration_sha256"]==registration_sha and
            q["start_step"]==prev and q["step"]==t and len(q["trace"])==t
            and q["before_model_sha256"]==(reg["initial_model_sha256"] if last is None else last["model_sha256"])
            and (last is None or trace_equal(q["trace"][:prev],last["trace"])),
            "chain identity")
        if reg.get("method")=="process_federated":
            expected=reg["initial_source_revision"] if last is None else last["source_revision"]
            require(q["before_source_revision"]==expected and t==prev+1,"process revision chain")
            if t%4==2:
                proposal=q["trace"][-1]
                require(proposal["parent_source_revision"]==expected and
                    proposal["candidate_source_revision"]==q["source_revision"],
                    "owner proposal and checkpoint revision disagree")
        prev=t;last=q
    if last is not None:
        require((root/f"step_{prev:06d}.pt").is_file() and not (root/f"retired_{prev:06d}.json").exists(),"latest payload must remain live")
    if metrics is not None:metrics.update(full_chain_seconds=time.perf_counter()-tic,
        checkpoint_hash_visits=visits,logical_checkpoint_hash_bytes=hashed,
        cumulative_receipt_trace_entries=trace_entries,retired_payloads=retired,
        full_history_byte_audit=retired==0,retention_policy=None if retention is None else retention["kind"])
    return prev,last

def same_learning_sources(old,src,root):
    """Strict old source bytes; allow only reversible generation clock edits.
    The training-time stream_language_value owner must remain byte-identical.
    No blanket exception for the shared cache module.
    """
    import hashlib
    allowed={"scripts/x369_geometric_p0.py","scripts/x369_geometric_campaign.py"}
    cache="scripts/x369_p0_cache_probe.py"
    for name,digest in old["files"].items():
        if name in allowed or src["files"].get(name)==digest:continue
        if name!=cache:return False
        raw=(Path(root)/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=src["files"].get(name):return False
        edits=[
            (b'    from scripts.x369_runtime_metrics import DecodeClock\n    clock=DecodeClock()\n    min_margin=None\n    with torch.inference_mode():',b'    min_margin=None\n    with torch.inference_mode():'),
            (b'            v=int(logits.argmax())\n            clock.decision(v!=eos)\n            if v==eos:',b'            v=int(logits.argmax())\n            if v==eos:'),
            (b'                cache_equivalence_certified=False,latency=clock.receipt())',b'                cache_equivalence_certified=False)'),
            (b'    from scripts.x369_runtime_metrics import DecodeClock\n    timer=DecodeClock()\n    peak_attention_bytes=0\n    kv=hist=None;position=clock=0;',b'    peak_attention_bytes=0\n    kv=hist=None;position=clock=0;'),
            (b'            v=int(z.argmax())\n            timer.decision(v!=eos)\n            if v==eos:',b'            v=int(z.argmax())\n            if v==eos:'),
            (b'    return dict(ids=generated,stop=stop,latency=timer.receipt(),prompt_ids=',b'    return dict(ids=generated,stop=stop,prompt_ids=')]
        for after,before in edits:
            if raw.count(after)!=1:return False
            raw=raw.replace(after,before,1)
        if hashlib.sha256(raw).hexdigest()!=digest:return False
    return True

def continuation(s,src,gpu,mode,model,args,queue_authority=None):
    """Immutable parent handoff; only orchestration files may change.
    Retain absolute cursor, deterministic corruption/coordinate schedule,
    RNG and (where present) optimizer state. No changed corpus or update
    rule may be labelled same-rule continuation.
    """
    link=s.get("continuation")
    if link is None:return None,None
    parent=Path(link["run"]).resolve(strict=True)
    mp=parent/"registration.json"
    require(file_sha256(mp)==link["registration_sha256"],"parent registration digest")
    old=strict_json(mp.read_bytes());t=link["step"]
    require(type(t) is int and t in old["schedule"] and t<s["steps"],"parent cursor")
    rp=parent/f"receipt_{t:06d}.json";cp=parent/f"step_{t:06d}.pt"
    require(file_sha256(rp)==link["receipt_sha256"] and file_sha256(cp)==s["teacher"]["sha256"],
            "parent committed bytes")
    end,_=chain(parent,old);require(t<=end,"parent chain")
    q=strict_json(rp.read_bytes())
    require(q["checkpoint_sha256"]==s["teacher"]["sha256"] and
            q["model_sha256"]==model_digest(model),"parent model")
    # Compare all original model and script bytes, except the runner and
    # campaign whose changes implement this segment handoff. New scripts
    # are allowed only as inert additions, not replacing existing owners.
    if queue_authority is None:
        require("queue_transition" not in s and same_learning_sources(old["source"],src,ROOT),
                "learning source changed; use explicit new warm branch instead")
    else:
        require(queue_authority["registration_sha256"]==link["registration_sha256"]
                and queue_authority["receipt_sha256"]==link["receipt_sha256"],"queue transition authority")
    os=old["spec"]
    for k in ("tokenizer","train_ids","dev_ids"):
        require(os[k]["sha256"]==s[k]["sha256"],"continuation asset "+k)
    require(os.get("route_metric","source_euclidean")==s.get("route_metric","source_euclidean"),"continuation metric")
    require(os.get("hyperfabric_residual")==s.get("hyperfabric_residual"),"continuation residual")
    for k,default in (("optimizer_control",None),("joint_secant",False),
                      ("adamw_fibre",False),("sparse_credit",None),("moment_feature",None),("recurrent_executor","source"),("eval_batch",1),("resident_forward",None),("spv_forward",None)):
        if k=="spv_forward" and queue_authority is not None:continue # exact replacement already verified
        require(os.get(k,default)==s.get(k,default),"continuation learning rule "+k)
    if any(s.get(k) for k in ("optimizer_control","joint_secant","adamw_fibre","sparse_credit")) or args.method in ("adaptive_fibre","adaptive_moment"):
        require(old["source"]==src,"new optimizer/attention continuation requires identical learning source")
    for k in ("seed","batch","learning_rate","grad_clip","lambda_geo","mode","train_scope","use_resonator"):
        require(os.get(k)==s.get(k),"continuation setting "+k)
    for k in ("objective","method","prefix","rounds","sigma","geometry","eval_rows"):
        require(old[k]==getattr(args,k),"continuation operation "+k)
    require(old["runtime"]==gpu and old["execution"]==mode and
        old["trainable"]==[n for n,p in model.named_parameters() if p.requires_grad],
        "continuation runtime/execution/trainables")
    groups=None if args.method not in ("federated","process_federated") else [
        list(range(i,model.cfg.moe_experts,args.workers)) for i in range(args.workers)]
    require(old["training_owner_groups"]==groups,"continuation owner groups")
    saved=torch.load(cp,map_location="cpu",weights_only=True)
    require(saved["registration_sha256"]==link["registration_sha256"] and
            saved["step"]==t and trace_equal(saved["trace"],q["trace"]) and
            len(saved["trace"])==t and saved["config"]==dataclasses.asdict(model.cfg),
            "parent state")
    result=dict(step=t,parent_run=str(parent),registration_sha256=link["registration_sha256"],
        receipt_sha256=link["receipt_sha256"],checkpoint_sha256=s["teacher"]["sha256"],
        parent_source=old["source"]["head"],same_learning_owners=queue_authority is None,
        absolute_cursor_preserved=True)
    if queue_authority is not None:
        require(saved["optimizer_state_dict"] is None and "rng_state" in saved,"actual original adaptive state")
        result["queue_transition"]=queue_authority
    return result,saved

def problem(ids,reg,seed):
    s=reg["spec"];return task(ids,reg["objective"],reg["prefix"],seed,reg["rounds"])

@torch.no_grad()
def evaluate(model,dev,reg,device,start,end,*,quality=False,extended=False):
    total=0;sum_ce=0.;correct=0;stats=[]
    if extended and not quality:raise ValueError("extended AR quality")
    batch=reg["spec"].get("eval_batch",1) if reg["objective"]=="ar" else 1
    require(type(batch) is int and batch>=1,"registered evaluation batch")
    for i in range(start,end,batch):
        ids=torch.as_tensor(dev[i:min(i+batch,end)].copy(),device=device,dtype=torch.long)
        pr=problem(ids,reg,reg["spec"]["seed"]+1000003+i)
        if quality:
            from scripts.x369_geometric_learning import loss
            x,y,attn,mask,prefix=pr
            logits,h,_,_=model(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=prefix,**kwargs(model))
            _,ce,n=loss(model,h,logits,y,mask)
            hits=int(((logits.argmax(-1)==y) if mask is None else (logits.argmax(-1)==y)[mask]).sum())
            correct+=hits
            if extended:
                from scripts.x369_runtime_metrics import quality_metrics
                stats.append(dict(quality_metrics(logits if mask is None else logits[mask],y if mask is None else y[mask]),target_tokens=n,top1_correct=hits))
        else:_,ce,n=forward(model,pr)
        total+=n;sum_ce+=float(ce)*n
    q=dict(start=start,end=end,loss_sum=sum_ce,target_tokens=total,ce_nats=sum_ce/total,
        perplexity=math.exp(sum_ce/total) if reg["objective"]=="ar" else None,
        masked_token_exp_ce=math.exp(sum_ce/total) if reg["objective"]=="block" else None,
        same_corruption_schedule=True)
    if quality:q.update(top1_correct=correct,top1_accuracy=correct/total)
    if extended:
        from scripts.x369_runtime_metrics import quality_join
        q.update(quality_join(stats),bits_per_token=q["ce_nats"]/math.log(2))
    return q

def main_run(a,lease=None,*,persistent_owner=None):
    spec=a.spec.resolve();s=strict_json(spec.read_bytes());assets=admission(s,spec.parent)
    resident_chunks=getattr(a,"resident_chunks",1)
    require(type(resident_chunks) is int and 1<=resident_chunks<=100,"bounded resident chunk count")
    if resident_chunks>1:
        require(a.action=="train" and a.objective=="ar" and a.method=="adaptive_unified"
            and (s.get("spv_forward") or {}).get("kind")=="resident_ar_consumer_cut_v2",
            "explicit multi-chunk trial only on original native consumer-cut AR lane")
    require(s["initialization"]=="warm" and s.get("train_scope","all_active")=="all_active",
            "warm all-active source; explicit new registration")
    require(s["mode"] in ("student","deployed"),"active source mode")
    optimizer_control=s.get("optimizer_control")
    require(optimizer_control is None or (a.method=="adamw" and isinstance(optimizer_control,dict)
        and set(optimizer_control)=={"kind","muon_lr"} and optimizer_control["kind"]=="muon"
        and type(optimizer_control["muon_lr"]) in (int,float)
        and math.isfinite(optimizer_control["muon_lr"]) and optimizer_control["muon_lr"]>0
        and hasattr(torch.optim,"Muon") and s.get("sparse_credit") is None),"registered native Muon control")
    joint_secant=s.get("joint_secant",False)
    require(type(joint_secant) is bool and (not joint_secant or
        a.method in ("adaptive","adaptive_cached","adaptive_unified","adaptive_fibre","adaptive_moment")),"registered coupled-secants rule")
    route_metric=s.get("route_metric","source_euclidean")
    require(route_metric in ("source_euclidean","fisher384","fisher_hyperfabric"),"route metric")
    require(route_metric=="source_euclidean" or a.method!="adamw","metric is a geometric optimizer rule")
    deterministic=s.get("deterministic_algorithms",True)
    require(type(deterministic) is bool,"deterministic source setting")
    # All matched arms use the same explicit runtime mode. Exact replay
    # is not replaced by a tolerance; fail if native ops are unsupported.
    torch.use_deterministic_algorithms(deterministic)
    src=source_identity(ROOT,s["source_head"])
    queue_authority=None
    if "queue_transition" in s:
        from scripts.x369_queue_transition import validate_transition,validate_child
        queue_authority=validate_transition(s,src,ROOT,persistent=persistent_owner is not None)
        if persistent_owner is None:validate_child(s,spec,a,lease)
        else:persistent_owner.validate_child(s,spec,a,lease,queue_authority)
    else:require(persistent_owner is None,"persistent owner requires original queue transition")
    from scripts.x369_startup import host_admission,model_bytes,prepare_c3,upload_complete,native_probe
    from scripts.x369_device_lease import write_atomic
    cpu_first=s.get("spv_forward") is not None
    if cpu_first:
        require(deterministic,"resident startup retains deterministic algorithms")
        budget=host_admission(assets["teacher"],extra_bytes=s["spv_forward"]["allocation_bytes"])
        mark("startup.host_admission","observed",**budget)
    def gpu_identity():
        if lease is not None:lease.arm(source_head=s["source_head"],spec_sha256=file_sha256(spec),output=str(a.output.resolve()),stage="hip.runtime_identity")
        gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
        if cpu_first:
            import os
            gpu["startup_runtime"]=dict(kernel=os.uname().release,device_pci=None if lease is None else lease.device,
                torch_git_version=str(torch.version.git_version),fill_policy_before=bool(torch.utils.deterministic.fill_uninitialized_memory),
                env={k:os.environ.get(k) for k in ("HSA_OVERRIDE_GFX_VERSION","ROC_ENABLE_PRE_VEGA","HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","HIP_LAUNCH_BLOCKING","HSA_ENABLE_SDMA","HSA_ENABLE_INTERRUPT")})
        return gpu
    gpu=gpu_identity() if not cpu_first else None
    def record_gpu(gpu):
        gpu["deterministic_algorithms"]=torch.are_deterministic_algorithms_enabled()
        if enabled():
            mark("child.identity","observed",action=a.action,case=a.preflight_case,source_head=s["source_head"],
                spec_sha256=file_sha256(spec),spec_path=str(spec),output=str(a.output.resolve()),runtime=gpu,
                spv_policy=s.get("spv_forward"))
        require(str(gpu["architecture"]).startswith("gfx803"),"native gfx803")
    if gpu is not None:record_gpu(gpu)
    donor=load_model(assets["teacher"],assets.get("config"),mmap=cpu_first)
    require(donor.cfg.moe_guarded_ffn==(s["mode"]=="student"),
            "strict student-only guarded or teacher-free deployed source")
    # admission(s,...) above independently rehashed all actual assets.
    # Reuse the exact isolation witness only from this registration's
    # unchanged source/spec, never from an unrelated cached input hash.
    prior_path=a.output.resolve()/"registration.json";prior_validation=None
    if prior_path.exists():
        prior_reg=strict_json(prior_path.read_bytes())
        require(prior_reg["spec"]==s and prior_reg["source"]==src,"prior input validation authority")
        prior_validation=prior_reg.get("data_validation")
    data_validation={}
    tr,dev,tok=validate_data(donor,assets,s,prior_validation=prior_validation,
        validation_out=data_validation)
    require(a.rounds>=1 and a.sigma>0 and math.isfinite(a.sigma)
            and 1<=a.eval_rows<=128 and 0<=a.prefix<tr.shape[1],"objective budget")
    eval_batch=s.get("eval_batch",1)
    require(type(eval_batch) is int and 1<=eval_batch<=a.eval_rows,"explicit dev batch within shard")
    probe=torch.as_tensor(tr[:1,:min(8,tr.shape[1])].copy(),dtype=torch.long)
    if cpu_first:
        budget=host_admission(assets["teacher"],live_bytes=model_bytes(donor),extra_bytes=s["spv_forward"]["allocation_bytes"])
        mark("startup.clone_host_admission","observed",**budget)
        with span("startup.cpu_c3_construction"):
            model,transfer=prepare_c3(donor,a.geometry,probe)
    else:model,transfer=transplant(donor,a.geometry,probe,"cuda:0")
    del donor
    kind=s.get("hyperfabric_residual")
    require(kind in (None,"pair","e8"),"explicit hyperfabric residual")
    require(route_metric!="fisher_hyperfabric" or model.cfg.d_model==384,"hyperfabric metric width")
    if kind is not None or model.cfg.moe_hyperfabric_residual is not None:
        require(not cpu_first,"CPU-first resident lane excludes optional transplants")
        from scripts.x369_hyperfabric_learning import transplant_hyperfabric
        model,weld=transplant_hyperfabric(model,kind,probe,"cuda:0")
        transfer.update(weld)
    from models.x369_fibre_attention import attention_mode,moment_feature
    # New independent control; legacy registrations retain their old rule.
    adamw_fibre=s.get("adamw_fibre",False)
    sparse_credit=s.get("sparse_credit")
    require(type(adamw_fibre) is bool and (not adamw_fibre or a.method=="adamw"),"explicit fibre AdamW control")
    require(sparse_credit is None or (adamw_fibre and isinstance(sparse_credit,dict)
        and set(sparse_credit)=={"max_nodes","output_tolerance","mass_tolerance"}
        and type(sparse_credit["max_nodes"]) is int and sparse_credit["max_nodes"]>=1
        and all(type(sparse_credit[k]) in (int,float) and math.isfinite(sparse_credit[k])
            and sparse_credit[k]>=0 for k in ("output_tolerance","mass_tolerance"))
        and sparse_credit["mass_tolerance"]<1 and a.objective=="ar"),"registered sparse credit policy")
    selected_attention={"adaptive_fibre":"fibre","adaptive_moment":"moment369"}.get(a.method,"fibre" if adamw_fibre else "kv")
    require(model.cfg.attention_mode=="kv" or model.cfg.attention_mode==selected_attention,"explicit attention checkpoint/method mismatch")
    if selected_attention!="kv":
        require("continuation" not in s or model.cfg.attention_mode==selected_attention,"continuation cannot change attention rule")
        attention_mode(model,selected_attention)
        if selected_attention=="moment369":moment_feature(model,s.get("moment_feature",model.cfg.moment_feature))
        transfer.update(attention_mode=selected_attention,moment_feature=model.cfg.moment_feature,original_weight_tensors_retained=True,source_function_equivalence_claimed=False)
    if cpu_first:
        gpu=gpu_identity();record_gpu(gpu)
    model,mode=initialise(model,s);model.eval()
    from models.x369_fixed_recurrent_executor import MODES,set_mode
    recurrent_executor=s.get("recurrent_executor","source")
    require(recurrent_executor in MODES,"registered recurrent executor")
    if recurrent_executor!="source":
        require(a.objective=="ar" and a.method in ("adamw","adaptive_unified","adaptive")
            and kind is None and model.cfg.moe_hyperfabric_residual is None
            and s.get("paired_training") is None and s.get("stream_training_window") is None
            and sparse_credit is None,"fixed-shape ordinary AR owner; no unverified hybrid")
        set_mode(model,recurrent_executor)
    from models.x369_resident_forward import policy as resident_policy
    resident=resident_policy(s)
    if resident is not None:
        require(a.objective=="ar" and a.method in ("adaptive","adaptive_unified")
            and recurrent_executor!="source" and torch.version.hip,
            "resident graph is explicit forward-only native AR")
    from models.x369_spv_model import policy as spv_policy
    spv=spv_policy(s)
    if spv is not None:
        require(a.objective=="ar" and a.method=="adaptive_unified" and resident is None
            and kind is None and sparse_credit is None and s.get("paired_training") is None
            and s.get("stream_training_window") is None and s.get("use_resonator",False) is False
            and model.cfg.attention_mode=="kv" and route_metric=="source_euclidean",
            "explicit resident AR alternating head/full adaptive schedule")
    from scripts.x369_paired_learning import admit_pair_data,check_pair_bytes
    paired=admit_pair_data(s,spec.parent,model)
    require(a.method!="adaptive_paired" or paired is not None,"paired arm needs explicit reviewed corpus")
    from scripts.x369_moment_hybrid import policy as retrieval_policy
    retrieval=retrieval_policy(s.get("moment_retrieval"))
    stream_window=s.get("stream_training_window")
    require(retrieval is None or stream_window is not None,"retrieval requires explicit segmented training window")
    require(stream_window is None or (type(stream_window) is int and 1<=stream_window<min(model.cfg.block_size+1,tr.shape[1]-1)), "stream window must expose a training boundary")
    require(a.method!="adaptive_stream" or (stream_window is not None and a.objective=="ar"),"stream arm needs explicit segmented AR policy")
    require("continuation" not in s or stream_window is None,"stream objective needs explicit new warm branch")
    require("continuation" not in s or paired is None,"paired corpus requires explicit new warm registration")
    require(model.cfg.moe_route_geometry=="c2_c3_residual" and not model.cfg.moe_shared_e8_history,
            "coherent C3 independent-history deployment lane")
    training_groups=None
    if a.method in ("federated","process_federated"):
        require(2<=a.workers<=model.cfg.moe_experts,"training worker count")
        training_groups=[list(range(i,model.cfg.moe_experts,a.workers)) for i in range(a.workers)]
    require(a.method!="process_federated" or s["chunk_steps"]==1,"process proposals require one-step source checkpoint transactions")
    if cpu_first:
        transfer.update(startup_policy="complete_dense_copy_v1",deterministic_fill_restored=True)
    cont,parent_saved=continuation(s,src,gpu,mode,model,a,queue_authority)
    start=0 if cont is None else cont["step"]
    reg=dict(schema=SCHEMA,spec=s,source=src,runtime=gpu,objective=a.objective,
        training_owner_groups=training_groups,
        method=a.method,prefix=a.prefix,rounds=a.rounds,sigma=a.sigma,geometry=a.geometry,eval_rows=a.eval_rows,
        initial_model_sha256=model_digest(model),transfer=transfer,execution=mode,data_validation=data_validation,
        trainable=[n for n,p in model.named_parameters() if p.requires_grad],
        schedule=segment_schedule(start,s["steps"],s["chunk_steps"]),
        objective_includes_resonance=s["lambda_geo"]>0,dropout_and_ste_disabled=True,
        original_optimizer_resume=False,release_admitted=False)
    from scripts.x369_checkpoint_retention import policy as retention_policy
    retention=retention_policy(reg)
    process_mode=a.method=="process_federated"
    if process_mode:
        from scripts.x369_process_geometric_federation import source_revision
        from scripts.x369_process_owner_learning import durable_checkpoint,durable_receipt
        reg["initial_source_revision"]=source_revision(model)
        if cont is not None:
            parent_receipt=strict_json((Path(cont["parent_run"])/f"receipt_{start:06d}.json").read_bytes())
            require(parent_receipt["source_revision"]==reg["initial_source_revision"],"parent full source revision")
    if cont is not None:reg["continuation"]=cont
    d=a.output.resolve();mp=d/"registration.json"
    if cont is not None:
        parent=Path(cont["parent_run"])
        require(d!=parent and not d.is_relative_to(parent) and not parent.is_relative_to(d),"separate continuation directory")
    if mp.exists():require(strict_json(mp.read_bytes())==reg,"registration changed")
    else:
        require(a.action in ("train","eval","quality_eval","quality_eval_v2","preflight") and (not d.exists() or not any(d.iterdir())),
                "register new run with train/eval")
        d.mkdir(parents=True,exist_ok=True);(durable_receipt if process_mode else exclusive_json)(mp,reg)
    chain_metrics={};step,last=chain(d,reg,metrics=chain_metrics)
    saved=parent_saved
    if last is not None:
        if cpu_first:
            budget=host_admission(d/f"step_{step:06d}.pt",live_bytes=model_bytes(model),extra_bytes=s["spv_forward"]["allocation_bytes"])
            mark("startup.resume_host_admission","observed",**budget)
        saved=torch.load(d/f"step_{step:06d}.pt",map_location="cpu",weights_only=True,mmap=cpu_first)
        require(saved["registration_sha256"]==file_sha256(mp) and saved["step"]==step
            and trace_equal(saved["trace"],last["trace"]) and saved["config"]==dataclasses.asdict(model.cfg),
            "resume payload")
        model.load_state_dict(saved["model_state_dict"],strict=True)
        require(model_digest(model)==last["model_sha256"],"resume model")
        if process_mode:require(source_revision(model)==last["source_revision"],"resume full source revision")
    if saved is not None:
        require(len(saved["trace"])==step and all(v["step"]==i+1 and v["row_indices"]==deterministic_indices(len(tr),s["batch"],i+1,s["seed"])
                for i,v in enumerate(saved["trace"])),"resume sampler")
        if parent_saved is not None:require(trace_equal(saved["trace"][:start],parent_saved["trace"]),"parent trace changed")
    def final_upload():
        if not cpu_first:
            model.to("cuda:0");return
        # Only ordinary resident forward-only lane: no optimizer moments.
        # Full Vulkan cap is charged before upload; actual combined cap
        # remains enforced by ResidentAR throughout execution.
        payload=model_bytes(model);cap=s["spv_forward"]
        need=payload+cap["allocation_bytes"]
        require(need<=cap["combined_budget_bytes"] and need<=gpu["memory_bytes"],"startup GPU model plus Vulkan cap")
        if lease:
            dev=Path("/sys/bus/pci/devices")/lease.device
            total=int((dev/"mem_info_vram_total").read_text());used=int((dev/"mem_info_vram_used").read_text())
            require(need<=total-used,"startup physical VRAM headroom")
            mark("startup.vram_admission","observed",physical_total=total,physical_used=used,model_plus_vulkan_cap_bytes=need)
        budget=host_admission(assets["teacher"],live_bytes=payload,extra_bytes=cap["allocation_bytes"])
        mark("startup.final_resource_admission","observed",**budget,model_plus_vulkan_cap_bytes=need)
        proof=d/"native_startup.json"
        identity=dict(registration_sha256=file_sha256(mp),source_head=s["source_head"],runtime=gpu,
            model_sha256=reg["initial_model_sha256"],transfer=transfer)
        if transfer["transplant"] and proof.exists():
            witness=strict_json(proof.read_bytes())
            require(witness.get("identity")==identity and witness.get("native_exact_probe") is True,
                "native startup witness identity")
        elif transfer["transplant"]:
            require(step==0 and all(not bool(b.moe.c3_residual_weight.count_nonzero()) for b in model.blocks),
                "initial CPU zero-residual model required; resume needs original native witness")
        upload_complete(model,"cuda:0",before=lambda:lease.stage("hip.model_upload.begin") if lease else None,
            after=lambda:lease.stage("hip.model_upload.end") if lease else None)
        if transfer["transplant"] and not proof.exists():
            if lease:lease.stage("hip.native_c2_c3_probe.begin")
            result=native_probe(model,probe,zero_verified_on_cpu=True)
            write_atomic(proof,dict(identity=identity,**result))
            if lease:lease.stage("hip.native_c2_c3_probe.end")
    if cpu_first and saved is not None:
        # Parameters are already loaded. No further model_state_dict consumer.
        saved.pop("model_state_dict",None)
        if parent_saved is not None:parent_saved.pop("model_state_dict",None)
    if a.action=="future_decision":
        from scripts.x369_future_pair_decision import audit_model
        final_upload()
        ids=torch.as_tensor(dev[:1,:min(8,dev.shape[1])].copy(),device="cuda:0",dtype=torch.long)
        pr=task(ids,a.objective,min(a.prefix,ids.shape[1]-1),s["seed"],a.rounds)
        prior=None;resume_tag=""
        require((a.future_resume is None)==(a.future_resume_sha256 is None),"explicit future receipt and SHA")
        if a.future_resume is not None:
            require(file_sha256(a.future_resume)==a.future_resume_sha256,"future receipt digest")
            prior=strict_json(a.future_resume.read_bytes())
            require(prior["step"]==step and prior["registration_sha256"]==file_sha256(mp),"future receipt registration/step")
            resume_tag="_"+a.future_resume_sha256
        result=audit_model(model,pr,budget=a.future_edges,seconds=a.future_seconds,prior=prior)
        result.update(step=step,registration_sha256=file_sha256(mp),parent_future_receipt_sha256=a.future_resume_sha256)
        exclusive_json(d/f"future_decision_{step:06d}_{a.future_edges}_{a.future_seconds}{resume_tag}.json",result)
        print(json.dumps(result,allow_nan=False));return
    if a.action=="geometry_replay":
        from scripts.x369_unified_source_replay import audit_unified
        final_upload()
        ids=torch.as_tensor(dev[:1,:min(8,dev.shape[1])].copy(),device="cuda:0",dtype=torch.long)
        pr=task(ids,a.objective,min(a.prefix,ids.shape[1]-1),s["seed"],a.rounds)
        refinement=(ids[:,:pr[4]],ids.shape[1]-pr[4],a.rounds) if a.objective=="block" and pr[4]>0 else None
        result=audit_unified(model,pr,leech_lift=a.leech_lift,leech_sha=a.leech_lift_sha256,refinement=refinement)
        result.update(step=step,registration_sha256=file_sha256(mp))
        label="e8" if a.leech_lift_sha256 is None else a.leech_lift_sha256
        exclusive_json(d/f"geometry_replay_{step:06d}_{label}.json",result)
        print(json.dumps(result,allow_nan=False));return
    if a.action in ("federation","federation_process","federation_process_codec"):
        if a.action in ("federation_process","federation_process_codec"):
            from functools import partial
            from scripts.x369_process_geometric_federation import compare_process
            compare=partial(compare_process,compress=a.action=="federation_process_codec")
        else:
            from scripts.x369_local_geometric_federation import compare
        require(2<=a.workers<=model.cfg.moe_experts,"worker count")
        groups=[list(range(i,model.cfg.moe_experts,a.workers)) for i in range(a.workers)]
        ids=torch.as_tensor(dev[:1,:min(8,dev.shape[1])].copy(),dtype=torch.long)
        if a.objective=="block":
            x,_,attn,mask,prefix=task(ids,"block",min(a.prefix,ids.shape[1]-1),s["seed"],a.rounds)
            result=compare(model,x,groups,"cuda:0",refinement=(ids[:,:prefix],ids.shape[1]-prefix,a.rounds),
                attention_mask=attn.cuda(),denoise_mask=mask.cuda(),refinement_prefix=prefix,**kwargs(model))
        else:result=compare(model,ids,groups,"cuda:0",**kwargs(model))
        result.update(step=step,registration_sha256=file_sha256(mp),release_admitted=False)
        exclusive_json(d/f"{a.action}_{step:06d}_{a.workers}.json",result)
        print(json.dumps(result,allow_nan=False));return
    registered_probe=a.action=="preflight" and a.preflight_case=="registered_update"
    if registered_probe:
        require(step==start==0 and a.method!="process_federated","disposable fresh registered update only")
    parts=None
    if (a.action=="train" or registered_probe) and a.method=="federated":
        from scripts.x369_local_geometric_federation import Partition,owned_step
        parts=[Partition(b.moe,training_groups,"cuda:0") for b in model.blocks]
    initial_banks=None
    if persistent_owner is not None:
        persistent_owner.capture(model,step,d/f"step_{step:06d}.pt" if last is not None else assets["teacher"])
    if a.action=="preflight" and a.preflight_case=="spv_setup":
        require(queue_authority is not None and step==start==8 and spv is not None,"exact setup snapshot scope")
        from models.x369_bank_snapshot import InitialBanks
        from scripts.x369_queue_transition import sha
        plan=strict_json((spec.parent/"plan.json").read_bytes())
        manifest_path=spec.parent/"initial-bank-snapshot.json"
        require(sha(manifest_path)==plan["initial_bank_snapshot_sha256"],"prepared snapshot receipt")
        expected_snapshot=strict_json(manifest_path.read_bytes())
        with span("snapshot.cpu.capture"):
            initial_banks=InitialBanks(model,reg["initial_model_sha256"])
        require(initial_banks.manifest==expected_snapshot,"actual CPU snapshot equals prepared manifest")
    final_upload()
    if resident is not None:
        from models.x369_resident_forward import attach
        attach(model,s["batch"],tr.shape[1]-1,resident["reserved_cap_bytes"],resident.get("tile_tokens"))
    if a.action=="preflight" and a.preflight_case=="spv_setup":
        require(queue_authority is not None and step==start==8 and spv is not None,"exact step8 setup-only admission")
        from models.x369_spv_model import ResidentAR
        with span("snapshot.hip.seal_before_vulkan"):
            bank_seal=initial_banks.seal_native(model,expected_snapshot)
        before=bank_seal["model_sha256"]
        with step_scope(step),span("vulkan.source_setup_only"):
            with ResidentAR(model,s["batch"],tr.shape[1]-1,spv,setup_only=True,initial_banks=initial_banks) as backend:
                require(backend.plan_sha is not None and backend.s.submissions==0 and backend.s.dispatches==0
                    and backend.s.setup_only,"record-only setup receipt")
                result=dict(plan_sha256=backend.plan_sha,device=backend.s.device_info,
                    allocated_bytes=backend.s.allocated,programs=len(backend.s.programs),
                    vulkan_submissions=0,vulkan_dispatches=0,checkpoint_written=False,
                    initial_bank_seal=bank_seal,initial_bind_bytes=backend.snapshot_bind_bytes,
                    initial_bind_inputs_verified=True,initial_bind_submitted=False)
            require(backend.s.closed and not backend.s.poisoned,"setup-only clean Vulkan teardown")
        with span("snapshot.hip.verify_after_vulkan_close"):
            require(model_digest(model)==before,"setup-only model changed")
        require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"setup source changed")
        q=dict(case="spv_setup",step=step,registration_sha256=file_sha256(mp),model_before_sha256=before,
            result=result,checkpoint_written=False,release_admitted=False)
        exclusive_json(d/f"preflight_{step:06d}_spv_setup.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="preflight" and a.preflight_case in ("spv_model","spv_local"):
        require(step==start and (start==0 or queue_authority is not None) and spv is not None,
                "fresh or exact step8 queue-transition resident source admission")
        from models.x369_spv_model import ResidentAR,admit,admit_local,RetainedRouteBaselineRefusal
        rows=deterministic_indices(len(tr),s["batch"],start+1,s["seed"])
        ids=torch.as_tensor(tr[rows].copy(),device="cuda:0",dtype=torch.long)
        before=model_digest(model);pr=problem(ids,reg,s["seed"]+start+1)
        with step_scope(step),span("vulkan.source_admission",case=a.preflight_case):
            try:
                if persistent_owner is not None:
                    with persistent_owner.open(model,s["batch"],pr[0].shape[1],spv) as backend:
                        from scripts.x369_spv_learning import source_observe
                        source,routes=source_observe(model,pr)
                        backend.begin_step(step+1,source,routes)
                        result=(admit_local if a.preflight_case=="spv_local" else admit)(backend,pr)
                        result["isolated_forced_restore"]=backend.finish_preflight(pr)
                else:
                    with ResidentAR(model,s["batch"],pr[0].shape[1],spv) as backend:
                        result=(admit_local if a.preflight_case=="spv_local" else admit)(backend,pr)
            except RetainedRouteBaselineRefusal as exc:
                # Context exit already ran vkDeviceWaitIdle and destruction.
                # The pinned stream catches VkErrorDeviceLost and sets poison,
                # so successful context exit alone is NOT positive evidence.
                require(persistent_owner is None and a.preflight_case=="spv_local" and backend.s.closed
                        and not backend.s.poisoned,"unqualified Vulkan refusal teardown")
                with span("hip.numerical_refusal_fence"):
                    torch.cuda.synchronize()
                require(model_digest(model)==before,"numerical refusal changed source")
                require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,
                        "SPIR-V source changed")
                if lease is not None:
                    lease.record_retained_route_refusal(exc,backend.last_route_fault)
                mark("vulkan.numerical_refusal_teardown","observed",
                     vulkan_closed_without_poison=True,hip_synchronized=True,gate_passed=False)
                raise
        require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"SPIR-V source changed")
        q=dict(case=a.preflight_case,objective=a.objective,method=a.method,step=step,
            registration_sha256=file_sha256(mp),model_before_sha256=before,
            disposable_model_after_sha256=model_digest(model),checkpoint_written=False,
            release_admitted=False,result=result,row_indices=rows)
        exclusive_json(d/f"preflight_{step:06d}_{a.preflight_case}.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="preflight" and a.preflight_case=="spv_recurrence":
        require(step==start==0 and a.objective=="ar" and resident is None
            and a.spv_core_root is not None and a.spv_core_head is not None
            and a.spv_cap_mib>0 and a.spv_tile>0,"fresh explicit DASHICORE source admission")
        from models.x369_spv_recurrence import actual_model_parity
        rows=deterministic_indices(len(tr),s["batch"],1,s["seed"])
        ids=torch.as_tensor(tr[rows].copy(),device="cuda:0",dtype=torch.long)
        before=model_digest(model)
        result=actual_model_parity(model,problem(ids,reg,s["seed"]+1),
            core_root=a.spv_core_root,core_head=a.spv_core_head,device_index=a.spv_device_index,
            cap=a.spv_cap_mib*1024**2,tile=a.spv_tile,layer=a.spv_layer)
        require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"SPIR-V source changed")
        q=dict(case="spv_recurrence",objective=a.objective,method=a.method,step=step,
            registration_sha256=file_sha256(mp),model_before_sha256=before,
            disposable_model_after_sha256=model_digest(model),checkpoint_written=False,
            release_admitted=False,result=result,row_indices=rows)
        suffix="" if a.spv_layer is None else f"_layer{a.spv_layer:03d}"
        exclusive_json(d/f"preflight_{step:06d}_spv_recurrence{suffix}.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="preflight" and a.preflight_case=="executor_parity":
        require(step==start==0 and recurrent_executor!="source","fresh fixed executor parity")
        from scripts.x369_executor_admission import executor_parity
        rows=deterministic_indices(len(tr),s["batch"],1,s["seed"])
        ids=torch.as_tensor(tr[rows].copy(),device="cuda:0",dtype=torch.long)
        before=model_digest(model)
        pr=problem(ids,reg,s["seed"]+1)
        if resident is not None:
            from scripts.x369_executor_admission import resident_parity,forward_only_parity
            result=forward_only_parity(model,pr,recurrent_executor)
            result["resident_forward"]=resident_parity(model,pr)
        else:result=executor_parity(model,pr,recurrent_executor)
        require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"parity source changed")
        q=dict(case="executor_parity",objective=a.objective,method=a.method,step=step,
            registration_sha256=file_sha256(mp),model_before_sha256=before,
            disposable_model_after_sha256=model_digest(model),checkpoint_written=False,
            release_admitted=False,result=result,row_indices=rows)
        exclusive_json(d/f"preflight_{step:06d}_executor_parity.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="preflight" and not registered_probe:
        from scripts.x369_attention_preflight import preflight
        ids=torch.as_tensor(tr[:1,:min(9,tr.shape[1])].copy(),device="cuda:0",dtype=torch.long)
        q=preflight(model,ids,a.objective,a.preflight_case,s["seed"],a.rounds,s["learning_rate"],a.sigma,retrieval)
        require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"preflight source changed")
        q.update(step=step,registration_sha256=file_sha256(mp))
        exclusive_json(d/f"preflight_{step:06d}_{a.preflight_case}.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="train" or registered_probe:
        if not step:
            # Actual source prefix/suffix equality on fixed first fit window.
            ids=torch.as_tensor(tr[:1].copy(),device="cuda:0",dtype=torch.long)
            pr=problem(ids,reg,s["seed"])
            x,_,attn,mask,prefix=pr
            with torch.no_grad():
                h=model(x,attention_mask=attn,denoise_mask=mask,refinement_prefix=prefix,**kwargs(model))[1]
                j=len(model.blocks)//2
                require(torch.equal(h,suffix_hidden(model,pr,j,prefix_state(model,pr,j))),"native suffix factorization")
        if step==s["steps"]:print(json.dumps(dict(status="complete",step=step)));return
        opt=None
        if saved:_restore_rng(saved["rng_state"])
        else:
            import random
            torch.manual_seed(s["seed"]);torch.cuda.manual_seed_all(s["seed"])
            np.random.seed(s["seed"]);random.seed(s["seed"])
        if a.method=="adamw":
            if optimizer_control is None:
                opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=s["learning_rate"])
            else:
                from scripts.x369_muon_control import MuonControl
                opt=MuonControl(model,s["learning_rate"],optimizer_control["muon_lr"])
            if saved:_optimizer_state_compatible(opt,saved["optimizer_state_dict"])
        elif saved:require(saved["optimizer_state_dict"] is None,"unexpected reverse optimizer state")
        trace=[] if saved is None else list(saved["trace"])
        targets=[t for t in reg["schedule"] if t>step][:resident_chunks]
        require(bool(targets),"remaining registered chunks")
        backend=None
        resident_session=None
        if resident_chunks>1:
            import uuid
            require(lease is not None and lease.armed,"resident trial requires armed device lease")
            resident_session=dict(session_id=uuid.uuid4().hex,lease_attempt_id=lease.row["attempt_id"],
                first_step=step,targets=targets)
        for target in targets:
            end=target
            if retention is not None and not registered_probe:
                from scripts.x369_checkpoint_retention import admit_space,retire
                from scripts.x369_process_owner_learning import durable_receipt
                # Recover a crash after successor publication but before
                # retirement; chain has already validated every retained byte.
                if last is not None:retire(d,reg,step,file_sha256,strict_json,durable_receipt)
                admit_space(d,reg)
            before=model_digest(model);torch.cuda.reset_peak_memory_stats()
            before_revision=source_revision(model) if process_mode else None
            spv_setup=0.
            if spv is not None and backend is None:
                from models.x369_spv_model import ResidentAR
                setup_start=time.perf_counter()
                with span("vulkan.resident_setup"):
                    backend=(ResidentAR(model,s["batch"],tr.shape[1]-1,spv) if persistent_owner is None else
                        persistent_owner.open(model,s["batch"],tr.shape[1]-1,spv))
                spv_setup=time.perf_counter()-setup_start
            for t in range(step+1,end+1):
                rows=deterministic_indices(len(tr),s["batch"],t,s["seed"])
                ids=torch.as_tensor(tr[rows].copy(),device="cuda:0",dtype=torch.long)
                pr=problem(ids,reg,s["seed"]+t)
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                allocated_before=torch.cuda.memory_allocated();tic=time.perf_counter()
                if backend is not None:
                    from scripts.x369_spv_learning import step as resident_step
                    try:
                        with step_scope(t),span("learning.update",corpus_rows=list(map(int,rows)) if enabled() else None):
                            q=resident_step(backend,model,pr,t,s["learning_rate"],a.sigma,coupled=joint_secant)
                    except ValueError as exc:
                        raise ValueError(f"resident update refused at step={t}, corpus_rows={list(map(int,rows))}: {exc}") from exc
                elif a.method=="process_federated" and t%4==2:
                    from scripts.x369_process_owner_learning import process_owned_step
                    layer=len(model.blocks)-1-((t//4)%len(model.blocks))
                    q=process_owned_step(model,pr,training_groups,layer,t,a.sigma)
                elif parts is not None and t%4==2:
                    layer=len(parts)-1-((t//4)%len(parts))
                    q=owned_step(model,pr,parts[layer],layer,t,a.sigma)
                elif a.method in ("adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment") and t%8==7:
                    from scripts.x369_adaptive_forward import adaptive_step,adaptive_family_visit,unified_family_slot
                    visit=adaptive_family_visit(t,len(model.blocks))
                    if a.method in ("adaptive_unified","adaptive_fibre","adaptive_moment"):
                        mode,index=unified_family_slot(visit,paired is not None,stream_window is not None and a.objective=="ar")
                    elif a.method=="adaptive_paired":
                        mode,index=unified_family_slot(visit,True,False)
                    elif a.method=="adaptive_stream":
                        mode,index=unified_family_slot(visit,False,True)
                    else:mode,index="ordinary",visit
                    if mode=="paired":
                        from scripts.x369_paired_learning import paired_step
                        q=paired_step(model,pr,paired,index,a.sigma)
                    elif mode=="stream":
                        from scripts.x369_p0_cache_probe import stream_language_value
                        def stream_objective():
                            return stream_language_value(model,pr,stream_window,True,model.cfg.attention_mode=="moment369",retrieval if model.cfg.attention_mode=="moment369" else None)+(dict(window=stream_window,retained_history=True,retained_attention=model.cfg.attention_mode=="moment369",retrieval=retrieval if model.cfg.attention_mode=="moment369" else None),)
                        q=adaptive_step(model,pr,index,a.sigma,objective=stream_objective,coupled=joint_secant)
                        q.update(segmented_training=True,model_forward_calls=q["full_source_calls"]*((pr[0].shape[1]+stream_window-1)//stream_window))
                    else:q=adaptive_step(model,pr,index,a.sigma,coupled=joint_secant)
                    q.update(active_family_objective=mode,active_family_visit=index)
                elif opt is None and kind is not None and t%(8 if a.method in ("adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment") else max(8,2*len(model.blocks)))==3:
                    from scripts.x369_hyperfabric_learning import (hyperfabric_step,
                        hyperfabric_layer_at,hyperfabric_suffix_step)
                    layers=len(model.blocks)
                    if a.method in ("adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment"):
                        from scripts.x369_adaptive_forward import adaptive_layer_at
                        layer=adaptive_layer_at(t,layers)
                    else:layer=hyperfabric_layer_at(t,layers)
                    if layer==layers-1:
                        q=hyperfabric_step(model,pr,s["learning_rate"],a.sigma)
                    else:
                        visit=((t-3)//(8 if a.method in ("adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment") else max(8,2*layers)))//layers
                        if a.method in ("adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment"):
                            from scripts.x369_adaptive_forward import adaptive_step
                            q=adaptive_step(model,pr,visit,a.sigma,layer=layer,reuse_local=a.method in ("adaptive_cached","adaptive_unified","adaptive_fibre","adaptive_moment"),coupled=joint_secant)
                        else:q=hyperfabric_suffix_step(model,pr,layer,visit,a.sigma)
                elif opt is None and kind is not None and t%(8 if a.method in ("adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment") else max(8,2*len(model.blocks)))==5:
                    from scripts.x369_hyperfabric_learning import endpoint_step
                    q=endpoint_step(model,pr,(t-5)//(8 if a.method in ("adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment") else max(8,2*len(model.blocks))),a.sigma)
                elif opt is None and route_metric in ("fisher384","fisher_hyperfabric") and t%(2*len(model.blocks))==1:
                    from scripts.x369_route_geometry384 import metric_route_step
                    q=metric_route_step(model,pr,s["learning_rate"],a.sigma,solver_chart=route_metric)
                elif opt is None:
                    # Odd steps touch source C3 router + head; fourth steps
                    # touch final even affine, neither is worker-owned.
                    if parts is not None and t%4==0 and model.blocks[-1].even_student is None:
                        raise ValueError("federated schedule requires final even affine")
                    q=geometric_step(model,pr,t,s["learning_rate"],a.sigma)
                else:
                    opt.zero_grad(set_to_none=True)
                    if recurrent_executor!="source":
                        from models.x369_fixed_recurrent_executor import begin_activity,finish_activity
                        begin_activity(model)
                    credit_receipt=None
                    if sparse_credit is None:v,ce,n=forward(model,pr)
                    else:
                        from models.x369_sparse_credit import attach_sparse_credit
                        with attach_sparse_credit(model,sparse_credit["max_nodes"],
                                sparse_credit["output_tolerance"],sparse_credit["mass_tolerance"]) as owners:
                            v,ce,n=forward(model,pr)
                        credit_receipt=[o.receipt() for o in owners]
                    require(bool(torch.isfinite(v)),"nonfinite objective")
                    torch.cuda.synchronize();backward_start=time.perf_counter()
                    v.backward()
                    activity=None if recurrent_executor=="source" else finish_activity(model)
                    torch.cuda.synchronize();backward_seconds=time.perf_counter()-backward_start
                    optimizer_start=time.perf_counter()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),s["grad_clip"],error_if_nonfinite=True)
                    opt.step()
                    torch.cuda.synchronize();optimizer_seconds=time.perf_counter()-optimizer_start
                    q=dict(train_ce_before=float(ce.detach()),target_tokens=n,backward_calls=1,
                        backward_seconds=backward_seconds,optimizer_seconds=optimizer_seconds)
                    if activity is not None:q.update(fixed_executor_activity=activity)
                    if credit_receipt is not None:q.update(sparse_credit=credit_receipt,development_consumer="dense_fibre")
                with step_scope(t),span("pytorch.existing_step_fence"):
                    torch.cuda.synchronize()
                secs=time.perf_counter()-tic
                if s.get("queue_transition",{}).get("schema") in ("x369.step8-stability-transition.v1","x369.step8-stability16-transition.v1","x369.step8-stability5m-transition.v1","x369.step8-stability10m-transition.v1","x369.step8-stability30m-transition.v1"):
                    # Read-only counters; missing interfaces remain explicit. No new GPU commands.
                    dev=Path("/sys/bus/pci/devices")/lease.device
                    memory={}
                    for name in ("mem_info_vram_used","mem_info_vram_total","mem_info_gtt_used","mem_info_gtt_total"):
                        try:memory[name]=int((dev/name).read_text())
                        except (OSError,ValueError):memory[name]=None
                    q["stability_memory_after_step"]=memory
                if backend is not None:
                    q["resident_setup_seconds"]=spv_setup if t==step+1 else 0.
                    secs+=q["resident_setup_seconds"]
                    if t==end and end==targets[-1]:
                        close_start=time.perf_counter()
                        with step_scope(t),span("vulkan.resident_close"):backend.close()
                        q["resident_close_seconds"]=time.perf_counter()-close_start
                        secs+=q["resident_close_seconds"]
                if resident is not None:
                    from models.x369_resident_forward import receipt as resident_receipt
                    q["resident_forward"]=resident_receipt(model)
                    require(torch.cuda.memory_reserved()<=resident["reserved_cap_bytes"],"resident forward reserved VRAM cap")
                require(bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()),"nonfinite model")
                q.update(step=t,row_indices=rows,seconds=secs,tokens_per_second=q["target_tokens"]/max(secs,1e-12),
                    recurrent_executor=recurrent_executor,
                    peak_bytes=torch.cuda.max_memory_allocated(),allocated_before_bytes=allocated_before,
                    peak_incremental_allocated_bytes=max(0,torch.cuda.max_memory_allocated()-allocated_before),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    worker_parameter_bytes=0 if parts is None else sum(p.worker_parameter_bytes for p in parts))
                trace.append(q);print(json.dumps(q,allow_nan=False),flush=True)
                if enabled():
                    with step_scope(t):mark("learning.step_receipt","observed",seconds=secs,
                        target_tokens=q["target_tokens"],tokens_per_second=q["tokens_per_second"],
                        peak_bytes=q["peak_bytes"],peak_reserved_bytes=q["peak_reserved_bytes"],
                        accepted=q.get("accepted"),spv_forward=q.get("spv_forward"))
            check_pair_bytes(paired)
            require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"source changed")
            if registered_probe:
                # Identical sampler, objective, dispatch and optimizer as first
                # production chunk; only publication is suppressed. Process
                # federation excluded because it owns external transactions.
                q=dict(case="registered_update",step=step,registration_sha256=file_sha256(mp),
                    objective=a.objective,method=a.method,attention_mode=model.cfg.attention_mode,
                    model_before_sha256=before,disposable_model_after_sha256=model_digest(model),
                    checkpoint_written=False,release_admitted=False,result=dict(
                        first_chunk_end=end,trace=trace,actual_registered_dispatch=True,
                        training_step_seconds=sum(v["seconds"] for v in trace),
                        peak_gpu_bytes=max(v["peak_bytes"] for v in trace),
                        checkpoint_clock_not_measured=True))
                exclusive_json(d/f"preflight_{step:06d}_registered_update.json",q)
                print(json.dumps(q,allow_nan=False));return
            floor=s.get("min_training_tok_s")
            if floor is not None and floor>=900.:
                current=[q for q in trace if step<q["step"]<=end]
                tokens=sum(q["target_tokens"] for q in current);seconds=sum(q["seconds"] for q in current)
                require(len(current)==end-step and seconds>0,"complete measured learning chunk")
                if tokens/seconds<floor and persistent_owner is not None:
                    require(end==targets[-1],"only terminal joined persistent group may refuse cleanly")
                    persistent_owner.performance_refusal(model,current,end,floor)
                    return
                require(tokens/seconds>=floor,
                    "production chunk below registered P0 learning throughput; checkpoint not advanced")
            if cont is not None:
                parent=Path(cont["parent_run"]);t=cont["step"]
                require(file_sha256(parent/"registration.json")==cont["registration_sha256"] and
                    file_sha256(parent/f"receipt_{t:06d}.json")==cont["receipt_sha256"],"parent identity changed")
            h=model_digest(model);cp=d/f"step_{end:06d}.pt"
            require(not cp.exists(),"checkpoint exists")
            from scripts.x369_process_owner_learning import durable_checkpoint,durable_receipt
            checkpoint_start=time.perf_counter()
            trace=canonical_trace(trace)
            payload=dict(model_state_dict=to_cpu_tree(model.state_dict()),config=dataclasses.asdict(model.cfg),
                registration_sha256=file_sha256(mp),step=end,trace=trace,
                optimizer_state_dict=None if opt is None else to_cpu_tree(opt.state_dict()),rng_state=_capture_rng())
            if retention is None:durable_checkpoint(cp,payload)
            else:
                from scripts.x369_process_owner_learning import durable_publish
                import shutil
                def write_bounded(f):
                    torch.save(payload,f);f.flush()
                    require(f.tell()<=retention["max_checkpoint_bytes"] and
                        shutil.disk_usage(d).free>=retention["reserve_bytes"],"checkpoint byte/reserve limit before publication")
                durable_publish(cp,write_bounded)
            checkpoint_write_seconds=time.perf_counter()-checkpoint_start
            reopen_start=time.perf_counter()
            # Verify the actual serialized complete state, not just weights.
            from scripts.x369_resume_parity import exact_tree
            loaded=torch.load(cp,map_location="cpu",weights_only=True)
            require(exact_tree(payload,loaded),"complete checkpoint roundtrip")
            boundary_rng=payload["rng_state"]
            del loaded,payload
            reopened=load_model(cp)
            require(model_digest(reopened)==h,"saved model reopen")
            checkpoint_reopen_seconds=time.perf_counter()-reopen_start
            receipt=dict(registration_sha256=file_sha256(mp),
                start_step=step,step=end,trace=trace,model_sha256=h,before_model_sha256=before,
                checkpoint_sha256=file_sha256(cp),release_admitted=False,
                checkpoint_metrics=dict(bytes=cp.stat().st_size,write_and_serialize_seconds=checkpoint_write_seconds,
                    reopen_verify_seconds=checkpoint_reopen_seconds,prior_chain=chain_metrics))
            if process_mode:
                revision=source_revision(model)
                require(source_revision(reopened)==revision,"saved full source revision")
                if end%4==2:
                    require(trace[-1]["parent_source_revision"]==before_revision and
                        trace[-1]["candidate_source_revision"]==revision,"owner transaction revision")
                receipt.update(source_revision=revision,before_source_revision=before_revision)
            if resident_session is not None:
                receipt["resident_session"]=dict(resident_session,
                    backend_retained_after_checkpoint=end!=targets[-1])
            durable_receipt(d/f"receipt_{end:06d}.json",receipt)
            if retention is not None:
                from scripts.x369_checkpoint_retention import retire
                retired=retire(d,reg,end,file_sha256,strict_json,durable_receipt)
                print(json.dumps(dict(status="retired_nonanchor_payloads",steps=retired,latest=end)),flush=True)
            if end!=targets[-1]:
                # Model is the committed authority, not the last speculative
                # resident proposal. Dirty bank versions reconcile on bind().
                # Reopen logically cold, retaining physical allocations.
                backend.valid=False
                backend.input_key=None
                backend.pending_cut=None
                _restore_rng(boundary_rng)
                del reopened,boundary_rng
                step=end
                last=receipt
                chain_metrics={}
                require(chain(d,reg,metrics=chain_metrics)[0]==step,"resident checkpoint chain")
    elif a.action=="stream_eval":
        from scripts.x369_p0_cache_probe import stream_language_value
        require(stream_window is not None,"explicit stream development policy")
        identity=dict(step=step,model_sha256=model_digest(model),registration_sha256=file_sha256(mp),
            ids_sha256=s["dev_ids"]["sha256"],window=stream_window,attention_mode=model.cfg.attention_mode,moment_feature=model.cfg.moment_feature)
        root=d/f"stream_dev_shards_{step:06d}";root.mkdir(exist_ok=True)
        parts=[];executed=False
        for i in range(len(dev)):
            out=root/f"row_{i:06d}.json"
            if not out.exists():
                if executed:break
                ids=torch.as_tensor(dev[i:i+1].copy(),device="cuda:0",dtype=torch.long)
                pr=task(ids,"ar",0,s["seed"],a.rounds)
                v,keep,n=stream_language_value(model,pr,stream_window,True)
                w,reset,m=stream_language_value(model,pr,stream_window,False)
                require(n==m and n>0 and all(bool(torch.isfinite(k)) for k in (v,w,keep,reset)),"stream dev target parity")
                require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"source changed")
                extra={}
                if model.cfg.attention_mode=="moment369":
                    for key,retain_h in (("moment_retained_ce",True),("moment_only_ce",False)):
                        v,ce,count=stream_language_value(model,pr,stream_window,retain_h,True)
                        require(count==n and bool(torch.isfinite(v)) and bool(torch.isfinite(ce)),"moment dev target parity")
                        extra[key]=float(ce)
                if retrieval is not None and model.cfg.attention_mode=="moment369":
                    v,ce,count=stream_language_value(model,pr,stream_window,True,True,retrieval)
                    require(count==n and bool(torch.isfinite(v)) and bool(torch.isfinite(ce)),"hybrid dev targets")
                    extra["hybrid_ce"]=float(ce)
                exclusive_json(out,dict(identity=identity,index=i,target_tokens=n,retained_ce=float(keep),reset_ce=float(reset),**extra))
                executed=True
            row=strict_json(out.read_bytes())
            require(row["identity"]==identity and row["index"]==i and row["target_tokens"]==dev.shape[1]-1
                and all(math.isfinite(row[k]) for k in ("retained_ce","reset_ce")),"stream dev shard")
            if model.cfg.attention_mode=="moment369":require(all(math.isfinite(row[k]) for k in ("moment_retained_ce","moment_only_ce")+(("hybrid_ce",) if retrieval is not None else ())),"moment dev shard")
            parts.append(row)
        complete=len(parts)==len(dev);q=dict(identity=identity,complete=complete,rows_done=len(parts),rows_total=len(dev))
        if complete:
            n=sum(v["target_tokens"] for v in parts)
            k=math.fsum(v["target_tokens"]*v["retained_ce"] for v in parts)/n
            z=math.fsum(v["target_tokens"]*v["reset_ce"] for v in parts)/n
            q.update(target_tokens=n,retained_ce=k,reset_ce=z,retained_perplexity=math.exp(k),reset_perplexity=math.exp(z),
                same_teacher_forced_targets=True,release_admitted=False)
            if model.cfg.attention_mode=="moment369":
                for key in ("moment_retained_ce","moment_only_ce")+(("hybrid_ce",) if retrieval is not None else ()):
                    q[key]=math.fsum(v["target_tokens"]*v[key] for v in parts)/n
                    q[key.replace("_ce","_perplexity")]=math.exp(q[key])
            out=d/f"stream_dev_{step:06d}.json"
            if out.exists():require(strict_json(out.read_bytes())==q,"stream eval changed")
            else:exclusive_json(out,q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="paired_eval":
        from scripts.x369_paired_learning import paired_value
        require(paired is not None,"paired development corpus")
        cases=paired["rows"]["development"]
        identity=dict(step=step,model_sha256=model_digest(model),registration_sha256=file_sha256(mp),
            manifest_sha256=paired["sha256"],split="development")
        root=d/f"paired_dev_shards_{step:06d}";root.mkdir(exist_ok=True)
        parts=[];executed=False
        for i,case in enumerate(cases):
            out=root/f"case_{i:06d}.json"
            if not out.exists():
                if executed:break
                value,details=paired_value(model,case,paired["config"]["geometry_weight"])
                require(bool(torch.isfinite(value)),"nonfinite paired dev")
                check_pair_bytes(paired)
                require(source_identity(ROOT,s["source_head"])==src,"source changed")
                exclusive_json(out,dict(identity=identity,index=i,case=case["id"],objective=float(value),**details))
                executed=True
            q=strict_json(out.read_bytes())
            require(q["identity"]==identity and q["index"]==i and q["case"]==case["id"],"paired dev shard")
            parts.append(q)
        complete=len(parts)==len(cases)
        q=dict(identity=identity,complete=complete,cases_done=len(parts),cases_total=len(cases))
        if complete:
            faces=[v for v in parts if v["interaction_ce"] is not None]
            q.update(paired_ce=math.fsum(v["paired_ce"] for v in parts)/len(parts),
                paired_correct=sum(v["paired_correct"] for v in parts),paired_targets=2*len(parts),
                interaction_ce=None if not faces else math.fsum(v["interaction_ce"] for v in faces)/len(faces),
                interaction_correct=sum(v["interaction_correct"] for v in faces),interaction_targets=len(faces),
                licensed_action_count=sum(v["licensed_action_count"] for v in parts),release_admitted=False)
            out=d/f"paired_dev_{step:06d}.json"
            if out.exists():require(strict_json(out.read_bytes())==q,"paired eval changed")
            else:exclusive_json(out,q)
        print(json.dumps(q,allow_nan=False))
    elif a.action in ("eval","quality_eval","quality_eval_v2","retention_eval"):
        retention=a.action=="retention_eval"
        extended=a.action in ("quality_eval_v2","retention_eval")
        quality=a.action!="eval"
        eval_kind=a.eval_objective or a.objective
        require(not quality or eval_kind=="ar","AR language quality receipt")
        evalreg=dict(reg,objective=eval_kind)
        ids_sha=s["dev_ids"]["sha256"];cohort=None
        if retention:
            from scripts.x369_runtime_metrics import evaluation_plan
            plan=evaluation_plan(s,spec.parent)
            require(plan is not None and a.cohort in plan["retention"],"registered retention cohort")
            cohort=plan["retention"][a.cohort]
            dev=np.load(cohort["path"],mmap_mode="r",allow_pickle=False)
            require(dev.dtype==np.int64 and dev.shape==(cohort["rows"],cohort["length"]) and 2<=dev.shape[1]<=model.cfg.block_size+1 and cohort["vocab"]==model.cfg.vocab_size and int(dev.min())>=0 and int(dev.max())<model.cfg.vocab_size,"retention token shape")
            ids_sha=cohort["sha256"]
        identity=dict(step=step,model_sha256=model_digest(model),registration_sha256=file_sha256(mp),
                      ids_sha256=ids_sha,objective=eval_kind)
        if retention:identity.update(cohort=a.cohort,plan_sha256=plan["sha256"])
        label=("quality_v2_" if extended else "quality_" if quality else "")+f"{eval_kind}_{step:06d}"
        if retention:label=f"retention_{a.cohort}_{step:06d}"
        root=d/f"dev_shards_{label}";root.mkdir(exist_ok=True)
        parts=[];executed=False
        for start in range(0,len(dev),a.eval_rows):
            end=min(start+a.eval_rows,len(dev));out=root/f"rows_{start:06d}.json"
            if not out.exists():
                if executed:break
                q=evaluate(model,dev,evalreg,"cuda:0",start,end,quality=quality,extended=extended);q.update(identity=identity)
                require(source_identity(ROOT,s["source_head"])==src and admission(s,spec.parent)==assets,"source changed")
                if retention:require(file_sha256(cohort["path"])==ids_sha,"retention bytes changed")
                exclusive_json(out,q);executed=True
            q=strict_json(out.read_bytes())
            require(q["identity"]==identity and q["start"]==start and q["end"]==end and
                    q["target_tokens"]>0 and math.isfinite(q["loss_sum"]),"dev shard")
            if quality:require(type(q["top1_correct"]) is int and 0<=q["top1_correct"]<=q["target_tokens"],"quality shard")
            parts.append(q)
        complete=bool(parts) and parts[-1]["end"]==len(dev)
        if complete:
            n=sum(q["target_tokens"] for q in parts);ce=math.fsum(q["loss_sum"] for q in parts)/n
            q=dict(identity=identity,complete=True,target_tokens=n,ce_nats=ce,
                perplexity=math.exp(ce) if eval_kind=="ar" else None,
                masked_token_exp_ce=math.exp(ce) if eval_kind=="block" else None,release_admitted=False)
            if quality:
                count=sum(p["top1_correct"] for p in parts);q.update(top1_correct=count,top1_accuracy=count/n)
            if extended:
                from scripts.x369_runtime_metrics import quality_join
                q.update(quality_join(parts),bits_per_token=ce/math.log(2))
            out=d/f"dev_{label}.json"
            if out.exists():require(strict_json(out.read_bytes())==q,"eval changed")
            else:exclusive_json(out,q)
        else:q=dict(identity=identity,complete=False,rows_done=parts[-1]["end"],rows_total=len(dev))
        print(json.dumps(q,allow_nan=False))
    elif a.action=="competence_eval":
        from scripts.x369_runtime_metrics import evaluation_plan
        from scripts.x369_capture_reverse_keys import tensors
        from scripts.x369_runtime_metrics import DecodeClock
        plan=evaluation_plan(s,spec.parent)
        require(a.objective=="ar" and plan is not None and a.cohort in plan["competence"],"registered AR competence cohort")
        cohort=plan["competence"][a.cohort];cases=cohort["rows"]
        require(cohort["vocab"]==model.cfg.vocab_size and cohort["max_symbols"]<=model.cfg.block_size,"native identity token vocabulary and context")
        identity=dict(step=step,model_sha256=model_digest(model),registration_sha256=file_sha256(mp),
            plan_sha256=plan["sha256"],bank_sha256=cohort["sha256"],cohort=a.cohort,split="dev")
        root=d/f"competence_{a.cohort}_shards_{step:06d}";root.mkdir(exist_ok=True)
        parts=[];executed=False
        for i,row in enumerate(cases):
            out=root/f"case_{i:06d}.json"
            if not out.exists():
                if executed:break
                x,y=tensors(row,"cuda:0")
                with torch.no_grad():
                    logits=model(x,**kwargs(model))[0];mask=y!=-100
                    ce=float(torch.nn.functional.cross_entropy(logits[mask],y[mask],reduction="sum"))
                    correct=int((logits[mask].argmax(-1)==y[mask]).sum())
                timer=DecodeClock();word=list(row["prefix"]);pred=[]
                with torch.no_grad():
                    for _ in row["answer"]:
                        z=model(torch.tensor([word],dtype=torch.long,device="cuda:0"),**kwargs(model))[0]
                        token=int(z[0,-1].argmax());timer.decision(True);pred.append(token);word.append(token)
                g=dict(ids=pred,latency=timer.receipt())
                require(math.isfinite(ce) and file_sha256(cohort["path"])==cohort["sha256"] and source_identity(ROOT,s["source_head"])==src,"competence evidence")
                q=dict(identity=identity,index=i,id=row["id"],domain=row["domain"],family=row["family"],
                    loss_sum=ce,target_tokens=len(row["answer"]),top1_correct=correct,
                    answer=row["answer"],prediction=g["ids"],exact=g["ids"]==row["answer"],
                    latency=g["latency"],live_donor=False)
                exclusive_json(out,q);executed=True
            q=strict_json(out.read_bytes())
            require(q["identity"]==identity and q["index"]==i and q["id"]==row["id"],"competence shard")
            parts.append(q)
        q=dict(identity=identity,complete=len(parts)==len(cases),cases_done=len(parts),cases_total=len(cases))
        if q["complete"]:
            n=sum(v["target_tokens"] for v in parts);ce=math.fsum(v["loss_sum"] for v in parts)/n
            q.update(ce_nats=ce,perplexity=math.exp(ce),target_tokens=n,
                top1_accuracy=sum(v["top1_correct"] for v in parts)/n,
                exact_match=sum(v["exact"] for v in parts)/len(parts),
                known_answer_length=True,semantic_quality_measured=False,release_admitted=False)
            out=d/f"competence_{a.cohort}_{step:06d}.json"
            if out.exists():require(strict_json(out.read_bytes())==q,"competence changed")
            else:exclusive_json(out,q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="fibre_rank_assay":
        from models.x369_rank_fibre import rank_assay
        require(a.objective=="ar" and 3<=a.fibre_tokens<=65,"bounded AR rank assay")
        ids=torch.as_tensor(dev[:1,:min(a.fibre_tokens,dev.shape[1])].copy(),device="cuda:0",dtype=torch.long)
        before=model_digest(model)
        require(not a.fibre_adaptive_cut or a.fibre_reopen_fraction is not None,"adaptive cut requires explicit maximum reopen fraction")
        require(not a.fibre_cold_source or a.fibre_adaptive_cut,"cold source requires adaptive cut")
        require(a.fibre_path_coupling is None or a.fibre_adaptive_cut,"path Hamiltonian requires adaptive cut")
        path=None if a.fibre_path_coupling is None else (a.fibre_path_coupling,a.fibre_path_site_cost)
        require(path is None or all(math.isfinite(v) and v>=0 for v in path),"finite nonnegative path costs")
        selective=None if a.fibre_reopen_fraction is None else (a.fibre_output_tolerance,a.fibre_reopen_fraction,a.fibre_adaptive_cut,a.fibre_cold_source,path)
        q=rank_assay(model,ids,a.fibre_rank,a.fibre_block,selective)
        require(model_digest(model)==before and source_identity(ROOT,s["source_head"])==src,"rank assay source changed")
        q.update(step=step,registration_sha256=file_sha256(mp))
        suffix="" if selective is None else f"_selective_{a.fibre_output_tolerance}_{a.fibre_reopen_fraction}"+("_budgeted" if a.fibre_adaptive_cut else "")+("_cold" if a.fibre_cold_source else "")+("" if path is None else f"_path_{path[0]}_{path[1]}")
        exclusive_json(d/f"fibre_rank_{step:06d}_{a.fibre_rank}_{a.fibre_tokens}_{a.fibre_block}{suffix}.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="fibre_assay":
        from scripts.x369_fibre_assay import assay
        require(a.objective=="ar" and 3<=a.fibre_tokens<=65,"bounded AR fibre assay")
        ids=torch.as_tensor(dev[:1,:min(a.fibre_tokens,dev.shape[1])].copy(),device="cuda:0",dtype=torch.long)
        q=assay(model,ids,a.fibre_block,a.fibre_tolerance)
        q.update(step=step,registration_sha256=file_sha256(mp),release_admitted=False)
        exclusive_json(d/f"fibre_assay_{step:06d}_{a.fibre_tokens}_{a.fibre_block}_{a.fibre_tolerance}.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="kv_replay":
        require(model.cfg.attention_mode=="kv","KV archive source required")
        from scripts.x369_kv_segment_codec import replay_archive
        from scripts.x369_process_geometric_federation import source_revision
        require(a.kv_archive is not None and a.kv_segment_sha256 is not None and a.kv_index is not None and a.objective=="ar","pinned archive replay")
        window=model.cfg.block_size if a.stream_window is None else a.stream_window
        authority=dict(source_revision=source_revision(model),registration_sha256=file_sha256(mp),step=step,
            window=window,retain_history=True,train_ids_sha256=s["train_ids"]["sha256"])
        q=replay_archive(model,a.kv_archive,authority,a.kv_index,a.kv_segment_sha256,"cuda:0",a.kv_replay_tokens)
        require(source_revision(model)==authority["source_revision"] and source_identity(ROOT,s["source_head"])==src,"replay source changed")
        exclusive_json(d/f"kv_replay_{step:06d}_{a.kv_segment_sha256}.json",q)
        print(json.dumps(q,allow_nan=False))
    elif a.action=="kv_fit":
        require(model.cfg.attention_mode=="kv","KV fit source required")
        from scripts.x369_kv_fit import fit_model,publish_fit
        from scripts.x369_process_geometric_federation import source_revision
        require(a.kv_fit is not None and a.kv_fit_sha256 is None and a.objective=="ar","fresh fit path")
        window=model.cfg.block_size if a.stream_window is None else a.stream_window
        scope=dict(source_revision=source_revision(model),registration_sha256=file_sha256(mp),step=step,
            window=window,train_ids_sha256=s["train_ids"]["sha256"])
        fit=fit_model(model,tr,scope,a.kv_fit_rows,"cuda:0")
        require(source_revision(model)==scope["source_revision"] and source_identity(ROOT,s["source_head"])==src
            and admission(s,spec.parent)==assets,"fit source changed")
        publish_fit(a.kv_fit,fit)
        print(json.dumps(dict(fit_sha256=fit.digest,bytes=len(fit.packet),scope=scope,rows=fit.meta["rows"],
            segments=fit.meta["segments"],fit_seconds=fit.meta["fit_seconds"],release_admitted=False)))
    elif a.action=="generate":
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        generation_start=time.perf_counter();generation_base=torch.cuda.memory_allocated()
        streaming=a.decode in ("stream","stream_reset","stream_probe","stream_archive","stream_slab","stream_slab_probe","stream_moment","stream_moment_probe","stream_fibre_tree","stream_fibre_radix","stream_moment_hybrid")
        require(a.prompt is not None and 0<a.max_tokens and (streaming or a.max_tokens<model.cfg.block_size),"generation budget")
        require(not streaming or (a.objective=="ar" and a.max_tokens<=4096),"bounded AR streaming policy")
        if streaming:
            require(model.cfg.attention_mode=="kv" or a.decode in ("stream","stream_reset","stream_probe","stream_moment","stream_moment_probe","stream_fibre_tree","stream_fibre_radix","stream_moment_hybrid"),"KV-specific diagnostic requires original KV mode")
            from scripts.x369_p0_cache_probe import stream_generate
            ids=list(tok.encode(a.prompt)) or [tok.bos_id()]
            window=model.cfg.block_size if a.stream_window is None else a.stream_window
            require((a.decode=="stream_archive")== (a.kv_archive is not None),"explicit fresh archive path for stream_archive")
            archive=None
            if a.decode=="stream_archive":
                from scripts.x369_kv_segment_codec import SegmentArchive
                from scripts.x369_process_geometric_federation import source_revision
                from scripts.x369_kv_fit import FittedKV
                require((a.kv_fit is None)==(a.kv_fit_sha256 is None),"pinned fit snapshot")
                fit=None if a.kv_fit is None else FittedKV.read(a.kv_fit,a.kv_fit_sha256)
                authority=dict(source_revision=source_revision(model),registration_sha256=file_sha256(mp),
                    step=step,window=window,retain_history=True,train_ids_sha256=s["train_ids"]["sha256"])
                archive=SegmentArchive(a.kv_archive.resolve(),authority,len(model.blocks),a.kv_anchor_every,fit)
            require(a.decode not in ("stream_moment","stream_moment_probe") or model.cfg.attention_mode=="moment369","moment stream requires moment learner")
            require((a.decode=="stream_moment_hybrid")== (a.fine_archive is not None),"explicit fresh fine archive path")
            def run_stream(retain,retain_attention=False,fine_owners=()):
                torch.cuda.synchronize();tic=time.perf_counter()
                v=stream_generate(model,ids,a.max_tokens,tok.eos_id(),kwargs(model),"cuda:0",window,retain,archive=archive,retain_attention=retain_attention,fine_owners=fine_owners)
                torch.cuda.synchronize();secs=time.perf_counter()-tic
                return dict(v,text=tok.decode(v["ids"]),seconds=secs,tokens_per_second=len(v["ids"])/max(secs,1e-12))
            if a.decode=="stream_moment_hybrid":
                from scripts.x369_moment_hybrid import attach_hybrid
                from scripts.x369_process_geometric_federation import source_revision
                require(retrieval is not None and window==stream_window and model.cfg.attention_mode=="moment369","registered hybrid policy/window")
                scope=dict(source_revision=source_revision(model),registration_sha256=file_sha256(mp),step=step,window=window)
                with attach_hybrid(model,retrieval,a.fine_archive.resolve(),scope) as owners:q=run_stream(True,True,owners)
                q["fine_archive_disk_bytes"]=sum(p.stat().st_size for p in a.fine_archive.iterdir() if p.is_file())
                q["retrieval_policy"]=retrieval;q["moment_feature"]=model.cfg.moment_feature
            elif a.decode=="stream_fibre_radix":
                from models.x369_fibre_tree import attach_radix_tree
                require(model.cfg.attention_mode=="fibre" and 1<=a.fibre_max_nodes<=4096,"registered frozen radix source")
                torch.cuda.reset_peak_memory_stats()
                with attach_radix_tree(model,a.fibre_max_nodes,a.fibre_tolerance) as owners:
                    q=run_stream(True);q["radix"]=[o.receipt() for o in owners]
                q["peak_gpu_bytes"]=torch.cuda.max_memory_allocated()
                q["experimental_approximation"]=True;q["native_rounding_certified"]=False
            elif a.decode=="stream_fibre_tree":
                from models.x369_fibre_tree import attach_tree
                with attach_tree(model,a.fibre_block,a.fibre_tolerance) as owners:
                    q=run_stream(True);q["tree"]=[o.receipt() for o in owners]
                q["experimental_approximation"]=True;q["native_rounding_certified"]=False
            elif a.decode=="stream_moment_probe":
                keep=run_stream(True,True);reset=run_stream(True,False)
                q=dict(retained=keep,reset=reset,same_generated_ids=keep["ids"]==reset["ids"],
                    matched_policy_except_attention_moment_reset=True,timing_order_controlled=False)
            elif a.decode=="stream_moment":q=run_stream(True,True)
            elif a.decode=="stream_slab_probe":
                from scripts.x369_native_kv_slab import probe_stream
                q=probe_stream(model,ids,a.max_tokens,tok.eos_id(),kwargs(model),"cuda:0",window)
                q["text"]=tok.decode(q["selected"]["ids"])
            elif a.decode=="stream_slab":
                from scripts.x369_native_kv_slab import attach_native_slab
                torch.cuda.reset_peak_memory_stats()
                with attach_native_slab(model,window) as owners:
                    q=run_stream(True);q["native_slab"]=[o.receipt() for o in owners]
                    q["peak_gpu_bytes"]=torch.cuda.max_memory_allocated()
                q["native_slab_experimental"]=True;q["source_parity_checked"]=False
            elif a.decode=="stream_probe":
                keep=run_stream(True);reset=run_stream(False)
                q=dict(retained=keep,reset=reset,same_generated_ids=keep["ids"]==reset["ids"],
                    matched_policy_except_recurrent_reset=True,timing_order_controlled=False)
            else:q=run_stream(a.decode in ("stream","stream_archive"))
        elif a.objective=="ar":
            from scripts.x369_p0_cache_probe import generate as ar_cached
            ids=list(tok.encode(a.prompt)) or [tok.bos_id()]
            require(all(0<=v<model.cfg.vocab_size for v in ids),"prompt tokens")
            ids=ids[-(model.cfg.block_size-a.max_tokens):]
            def decode_ar(cached):
                torch.cuda.synchronize();tic=time.perf_counter()
                q=ar_cached(model,ids,a.max_tokens,tok.eos_id(),kwargs(model),"cuda:0",cached)
                torch.cuda.synchronize();secs=time.perf_counter()-tic
                return dict(q,text=tok.decode(q["ids"]),seconds=secs,
                    tokens_per_second=len(q["ids"])/max(secs,1e-12),cached=cached)
            if a.decode=="probe":
                full=decode_ar(False);cached=decode_ar(True)
                q=dict(full=full,cached=cached,same_ids=full["ids"]==cached["ids"] and full["stop"]==cached["stop"],
                    universal_equivalence_certified=False,timing_order_controlled=False)
            else:q=decode_ar(a.decode=="cached")
        else:
            ids=list(tok.encode(a.prompt)) or [tok.bos_id()]
            require(all(0<=v<model.cfg.vocab_size for v in ids),"prompt tokens")
            ids=ids[-(model.cfg.block_size-a.max_tokens):]
            x=torch.tensor([ids],device="cuda:0",dtype=torch.long)
            def decode(cached):
                torch.cuda.synchronize();tic=time.perf_counter()
                y,trace=refine(model,x,a.max_tokens,a.rounds,cached=cached)
                torch.cuda.synchronize();secs=time.perf_counter()-tic
                return dict(ids=y[0].tolist(),text=tok.decode(y[0].tolist()),refinement=trace,
                    seconds=secs,tokens_per_second=y.numel()/max(secs,1e-12),cached=cached)
            if a.decode=="probe":
                full=decode(False);cached=decode(True)
                q=dict(full=full,cached=cached,same_ids=full["ids"]==cached["ids"],
                    same_revision_trace=full["refinement"]==cached["refinement"],
                    universal_equivalence_certified=False,timing_order_controlled=False)
            else:q=decode(a.decode=="cached")
        torch.cuda.synchronize()
        generation_elapsed=time.perf_counter()-generation_start
        def diagnostics(v):
            ids=v.get("ids")
            if not isinstance(ids,list):return
            grams=[tuple(ids[i:i+3]) for i in range(max(0,len(ids)-2))]
            v.update(generated_tokens=len(ids),distinct_token_fraction=len(set(ids))/len(ids) if ids else None,
                repeated_trigram_fraction=1-len(set(grams))/len(grams) if grams else None,
                stopped_at_eos=v.get("stop")=="eos" if "stop" in v else None)
        diagnostics(q)
        for k in ("full","cached","retained","reset","selected"):
            if isinstance(q.get(k),dict):diagnostics(q[k])
        q.update(generation_measurement=dict(seconds=generation_elapsed,allocated_before_bytes=generation_base,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            peak_incremental_allocated_bytes=max(0,torch.cuda.max_memory_allocated()-generation_base),
            semantic_quality_measured=False),
            step=step,model_sha256=model_digest(model),objective=a.objective,
                 registration_sha256=file_sha256(mp),release_admitted=False,
                 generation_policy=dict(decode=a.decode,prompt=a.prompt,max_tokens=a.max_tokens,
                     prompt_token_ids=list(tok.encode(a.prompt)),
                     stream_window=window if streaming else None,
                     fibre_max_nodes=a.fibre_max_nodes if a.decode=="stream_fibre_radix" else None,
                     fibre_tolerance=a.fibre_tolerance if a.decode in ("stream_fibre_radix","stream_fibre_tree") else None))
        if a.generation_receipt is not None:exclusive_json(a.generation_receipt,q)
        print(json.dumps(q,ensure_ascii=False,allow_nan=False))
    else:print(json.dumps(dict(step=step,target=s["steps"],trace=[] if saved is None else saved["trace"])))

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","eval","quality_eval","quality_eval_v2","retention_eval","competence_eval","generate","status","federation","federation_process","federation_process_codec","geometry_replay","future_decision","paired_eval","stream_eval","kv_fit","kv_replay","fibre_assay","fibre_rank_assay","preflight"))
    p.add_argument("--spec",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--geometry",choices=("c2_c3_residual",),default="c2_c3_residual")
    p.add_argument("--objective",choices=("ar","block"),default="ar")
    p.add_argument("--method",choices=("geometric","adamw","federated","process_federated","adaptive","adaptive_paired","adaptive_cached","adaptive_stream","adaptive_unified","adaptive_fibre","adaptive_moment"),default="geometric")
    p.add_argument("--prefix",type=int,default=32);p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--sigma",type=float,default=.001);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--eval-rows",type=int,default=4)
    p.add_argument("--resident-chunks",type=int,default=1,help="explicit native AR trial; entire child still bounded by external supervisor")
    p.add_argument("--eval-objective",choices=("ar","block"));p.add_argument("--cohort")
    p.add_argument("--prompt");p.add_argument("--max-tokens",type=int,default=8)
    p.add_argument("--decode",choices=("full","cached","probe","stream","stream_reset","stream_probe","stream_archive","stream_slab","stream_slab_probe","stream_moment","stream_moment_probe","stream_fibre_tree","stream_fibre_radix","stream_moment_hybrid"),default="full")
    p.add_argument("--stream-window",type=int)
    p.add_argument("--fine-archive",type=Path)
    p.add_argument("--kv-archive",type=Path);p.add_argument("--kv-anchor-every",type=int,default=4)
    p.add_argument("--kv-fit",type=Path);p.add_argument("--kv-fit-sha256");p.add_argument("--kv-fit-rows",type=int,default=2)
    p.add_argument("--preflight-case",choices=("forward","cache","memory","update","registered_update","executor_parity","spv_recurrence","spv_model","spv_local","spv_setup"),default="forward")
    p.add_argument("--spv-core-root",type=Path);p.add_argument("--spv-core-head")
    p.add_argument("--spv-device-index",type=int,default=0);p.add_argument("--spv-cap-mib",type=int,default=2048)
    p.add_argument("--spv-tile",type=int,default=7);p.add_argument("--spv-layer",type=int)
    p.add_argument("--fibre-tokens",type=int,default=17);p.add_argument("--fibre-block",type=int,default=4)
    p.add_argument("--fibre-max-nodes",type=int,default=64)
    p.add_argument("--fibre-tolerance",type=float,default=.02)
    p.add_argument("--fibre-rank",type=int,default=48)
    p.add_argument("--fibre-reopen-fraction",type=float)
    p.add_argument("--fibre-adaptive-cut",action="store_true")
    p.add_argument("--fibre-cold-source",action="store_true")
    p.add_argument("--fibre-path-coupling",type=float)
    p.add_argument("--fibre-path-site-cost",type=float,default=1.)
    p.add_argument("--fibre-output-tolerance",type=float,default=.02)
    p.add_argument("--kv-index",type=int);p.add_argument("--kv-segment-sha256");p.add_argument("--kv-replay-tokens",type=int,default=128)
    p.add_argument("--generation-receipt",type=Path)
    p.add_argument("--leech-lift",type=Path);p.add_argument("--leech-lift-sha256")
    p.add_argument("--future-edges",type=int,default=16);p.add_argument("--future-seconds",type=float,default=30.)
    p.add_argument("--future-resume",type=Path);p.add_argument("--future-resume-sha256")
    return p.parse_args(argv)

def main():
    a=parse_args()
    if enabled():
        import sys
        mark("child.command","observed",argv=sys.argv)
    from scripts.x369_device_lease import device_session
    with device_session() as lease,run_lock(a.output.resolve()):main_run(a,lease)
if __name__=="__main__":main()
