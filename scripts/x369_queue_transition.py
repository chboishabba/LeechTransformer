"""Narrow authority for the *one* retained step8 queue diagnostic.

Not a general continuation exception. Original Leech-LILA / DASHI C3.
Pure policy checks are usable without torch or Vulkan.
"""
import copy,hashlib,json,subprocess
from pathlib import Path

ORIGINAL="ca603439528ed5137b2506f9df64f6e3e27b5080"
OLD_CORE="6a47eb1bcc435c32c80fe679d87c6b0b33d3def5"
CORE="bfb15a466bc3a8825d5eaa2fbb5112b6b46b2fda"
PERSISTENT_CACHE_CORE="2fce981d1a8f872a94d898d766fd5b7e1d2663a0"
BASE="b3e5d0fcb06fcc8a38b610007c9f7cf4674e7785"
CHECKPOINT="88e74c7ffd4cce3e9f1c40ac678fc123fc574cd90969b848137b9d09abbf1e52"
MODEL="78ddd16b889b94ec09c42fa8a96df625d586d4b286efd90fd4dc28abc3281f73"
RADV="0580ed99c59877b82218f842bbbc3625ee5e3b1230d0290176b016cc51bb445b"
FAILED_BOOT="c2a7e2a9-a250-4fd3-9c99-ff2d0db725b9"

def failed_boot(boot):
    return boot==FAILED_BOOT or boot in ("2708a364-cab5-417b-9c46-b773599dddd1","83ccf744-b114-4c42-8627-195dae4abf52") or boot.startswith("2708a364") or boot.startswith("83ccf744")
GFX="739e3d78a906cb2c0eddc05d56522e31cb3d0a29"
OBSERVER="0d320de39ff19073bfd14c0de2fe3bf878b74c3d"
SEAL="docs/receipts/x369_step8_queue_transition_source.json"
CHANGED={"models/x369_spv_model.py","models/x369_spv_recurrence.py","scripts/x369_gate_f_run.py","scripts/x369_geometric_p0.py"}
ADDED={"scripts/x369_isolated_forward.py","scripts/x369_runtime_phase_worker.py","models/x369_bank_snapshot.py","scripts/x369_dispatch_plan.py","scripts/x369_parallel2_contract.py",
       "scripts/x369_queue_transition.py","scripts/run_x369_step8_queue_transition.py"}
POLICY=dict(policy="graphics_compute_required",fence_timeout_ns=1_000_000_000)

# Fixed-work approximations to duration, not measured wall-time promises.
# Five-minute scope is unchanged; extensions are separate qualified groups.
STABILITY_PROFILES={
    12:("stability",90,900),
    16:("stability16",90,900),
    88:("stability5m",420,900),
    176:("stability10m",780,1200),
    528:("stability30m",2100,2700),
}

def stability_profile(updates,*,sequential=False):
    if updates is True:updates=12
    require(type(updates) is int and updates in STABILITY_PROFILES,"registered stability update count")
    require(type(sequential) is bool and (not sequential or updates in (176,528)),
            "only ten/thirty-minute sequential successors")
    stem,wait,observer=STABILITY_PROFILES[updates]
    start={176:96,528:272}[updates] if sequential else 8
    if sequential:stem+="-sequential"
    return dict(updates=updates,start=start,end=start+updates,sequential=sequential,wait=wait,observer=observer,
        plan="x369.step8-"+stem+"-plan.v1",
        transition="x369.step8-"+stem+"-transition.v1")



def require(ok,msg):
    if not ok:raise ValueError(msg)

STABILITY_BY_PLAN={p["plan"]:p for p in
    [stability_profile(n) for n in STABILITY_PROFILES]+[stability_profile(n,sequential=True) for n in (176,528)]}
STABILITY_BY_TRANSITION={v["transition"]:v for v in STABILITY_BY_PLAN.values()}

def sha(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    from scripts.x369_corpus_admission import strict_json
    return strict_json(Path(path).read_bytes())

def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],timeout=20)

def check_source_delta(old,src):
    require(old["head"]==ORIGINAL,"original source head")
    before=old["files"];after=src["files"]
    require(set(before)-set(after)==set() and set(after)-set(before)==ADDED,
            "exact added source inventory")
    require({k for k in before if before[k]!=after[k]}==CHANGED,
            "exact changed source inventory")

def source_seal(root,src):
    # The seal is committed separately from the implementation to avoid
    # a self-referential commit hash. The spec pins the actual clean HEAD;
    # all executable bytes must equal the sealed implementation revision.
    seal=json.loads(git(root,"show",src["head"]+":"+SEAL))
    require(set(seal)=={"schema","implementation_head","base_head"}
            and seal["schema"]=="x369.queue-transition-source.v1" and seal["base_head"]==BASE,
            "sealed transition implementation")
    impl=seal["implementation_head"]
    require(len(impl)==40 and git(root,"rev-parse",impl+"^").decode().strip()=="f13f828697a8695a6b7093b54250d2706fff22fa"
            and git(root,"rev-parse",impl+"~2").decode().strip()==BASE,
            "exact isolated forward implementation chain")
    require(not git(root,"diff","--name-only",impl,src["head"],"--","models","scripts","spv/comp").strip(),
            "unsealed executable changes")
    return impl

def changed_policy(old,new_core_root,*,persistent=False):
    p=copy.deepcopy(old)
    require(p["kind"]=="resident_ar_consumer_cut_v2" and p["core_head"]==OLD_CORE
        and p["tile_tokens"]==16 and p.get("port_mode")=="parallel2" and "queue_diagnostic" not in p,
        "original B64/T16/parallel2 backend")
    require(Path(new_core_root).is_absolute(),"absolute diagnostic core path")
    p.update(core_root=str(new_core_root),core_head=PERSISTENT_CACHE_CORE if persistent else CORE,queue_diagnostic=copy.deepcopy(POLICY))
    return p

def construct_spec(old,src_head,assets,parent,link,original_spec,original_sha,core_root,variant,*,persistent=False,stability=False):
    require((stability is False or stability is True or (type(stability) is int and stability in STABILITY_PROFILES)) and variant in ("uninterrupted","split") and (not stability or (persistent and variant=="uninterrupted")),"bounded variant")
    profile=stability_profile(stability) if stability else None
    horizon=profile["end"] if profile else 16
    new=copy.deepcopy(old)
    for k in ("checkpoint_retention","campaign_milestones"):new.pop(k,None)
    new.update(source_head=src_head,steps=horizon,chunk_steps=horizon-8 if stability else (8 if variant=="uninterrupted" else 4),
        teacher=dict(path=str(parent/"step_000008.pt"),sha256=CHECKPOINT),config=None,
        continuation=copy.deepcopy(link),spv_forward=changed_policy(old["spv_forward"],core_root,persistent=persistent),
        queue_transition=dict(schema=profile["transition"] if profile else "x369.step8-queue-transition.v1",variant=variant,
            original_spec=str(original_spec),original_spec_sha256=original_sha))
    for k,v in assets.items():
        if k not in ("teacher","config"):new[k]["path"]=str(v)
    return new

def construct_sequential_spec(parent_spec,src_head,parent,link,profile):
    require(profile["sequential"] is True and parent_spec["source_head"]==src_head and
        link["step"]==profile["start"],"exact sequential source and cursor")
    new=copy.deepcopy(parent_spec)
    start=profile["start"];cp=parent/f"step_{start:06d}.pt"
    new.update(steps=profile["end"],chunk_steps=profile["updates"],
        teacher=dict(path=str(cp),sha256=sha(cp)),continuation=copy.deepcopy(link))
    new["queue_transition"]["schema"]=profile["transition"]
    return new

def validate_sequential_transition(s,src,root,profile):
    """Only the observed terminal original learner checkpoint may be the
    next profile's initial state; no new learning rule or cursor replay."""
    from scripts.x369_persistent_transition import historical_sequential_parent
    q=s["queue_transition"];link=s["continuation"]
    require(set(link)=={"run","step","registration_sha256","receipt_sha256"} and
        link["step"]==profile["start"],"exact sequential cursor")
    parent=Path(link["run"]).resolve(strict=True)
    require(str(parent)==link["run"] and parent.name=="uninterrupted","canonical observed parent run")
    h=historical_sequential_parent(parent.parent,profile,src["head"])
    require(link==h["link"] and s["teacher"]==dict(path=h["checkpoint"],sha256=h["checkpoint_sha256"]),
            "exact observed parent registration, receipt and checkpoint")
    old=read(parent/"registration.json")
    require(old["source"]==src and old["spec"]["source_head"]==s["source_head"]==src["head"] and
        old["method"]=="adaptive_unified" and old["objective"]=="ar" and old["geometry"]=="c2_c3_residual",
        "same sealed original learning owner")
    previous=validate_transition(old["spec"],src,root,persistent=True)
    require(s==construct_sequential_spec(old["spec"],src["head"],parent,link,profile),
        "sequential spec may only advance cursor, checkpoint and profile")
    return dict(schema=q["schema"],variant=q["variant"],registration_sha256=link["registration_sha256"],
        receipt_sha256=link["receipt_sha256"],original_spec_sha256=q["original_spec_sha256"],
        checkpoint_sha256=h["checkpoint_sha256"],model_sha256=h["model_sha256"],
        original_source=ORIGINAL,implementation_head=previous["implementation_head"],
        execution_source=src["head"],execution_core=previous["execution_core"],queue_policy=POLICY["policy"],
        parent_plan_sha256=h["plan_sha256"],parent_result_sha256=h["result_sha256"],
        same_learning_mathematics_claimed=True,physical_parity_paid=False)

def validate_spec(old,s,*,persistent=False):
    q=s["queue_transition"]
    profile=STABILITY_BY_TRANSITION.get(q["schema"])
    stability=profile is not None
    horizon=profile["end"] if profile else 16
    require(set(q)=={"schema","variant","original_spec","original_spec_sha256"}
            and (q["schema"]=="x369.step8-queue-transition.v1" or (stability and persistent and q["variant"]=="uninterrupted"))
            and q["variant"] in ("uninterrupted","split"),"transition schema")
    require("continuation" not in old and "queue_transition" not in old
            and old["source_head"]==ORIGINAL and old["batch"]==64
            and old.get("recurrent_executor")=="factored_bmm"
            and old.get("min_training_tok_s",0)>=900 and old.get("deterministic_algorithms",True) is True
            and not any(old.get(k) for k in ("optimizer_control","joint_secant","adamw_fibre","sparse_credit","resident_forward","paired_training","stream_training_window","hyperfabric_residual","moment_retrieval","plato_keys")),
            "original registered adaptive lane")
    require(s["steps"]==horizon and s["chunk_steps"]==(horizon-8 if stability else (8 if q["variant"]=="uninterrupted" else 4))
            and s["config"] is None and "checkpoint_retention" not in s and "campaign_milestones" not in s,
            "bounded step8 to step16; retain diagnostic payloads")
    link=s["continuation"]
    require(set(link)=={"run","step","registration_sha256","receipt_sha256"} and link["step"]==8,
            "original absolute cursor")
    require(s["teacher"]==dict(path=str(Path(link["run"])/"step_000008.pt"),sha256=CHECKPOINT),
            "literal original checkpoint authority")
    require(s["spv_forward"]==changed_policy(old["spv_forward"],s["spv_forward"]["core_root"],persistent=persistent),
            "only changed execution policy")
    # Compare every other spec field, not a projection of known settings.
    ignored={"source_head","steps","chunk_steps","teacher","config","continuation",
             "spv_forward","queue_transition","checkpoint_retention","campaign_milestones"}
    def normalize(v):
        p={k:copy.deepcopy(x) for k,x in v.items() if k not in ignored}
        for k in ("tokenizer","train_ids","dev_ids","evaluation_plan"):
            if k in p:p[k].pop("path",None)
        return p
    require(normalize(old)==normalize(s),"unapproved original spec difference")

def validate_transition(s,src,root,*,persistent=False):
    q=s["queue_transition"]
    profile=STABILITY_BY_TRANSITION.get(q["schema"])
    if profile is not None and profile["sequential"]:
        require(persistent,"sequential original profile requires dedicated isolated owner")
        return validate_sequential_transition(s,src,root,profile)
    link=s["continuation"];parent=Path(link["run"]).resolve(strict=True)
    require(str(parent)==link["run"],"canonical parent")
    mp=parent/"registration.json";rp=parent/"receipt_000008.json";cp=parent/"step_000008.pt"
    require(sha(mp)==link["registration_sha256"] and sha(rp)==link["receipt_sha256"] and sha(cp)==CHECKPOINT,
            "immutable parent bytes")
    old=read(mp);receipt=read(rp)
    original=Path(q["original_spec"]).resolve(strict=True)
    require(sha(original)==q["original_spec_sha256"] and read(original)==old["spec"],
            "original registered spec bytes")
    require(old["objective"]=="ar" and old["method"]=="adaptive_unified" and old["geometry"]=="c2_c3_residual"
            and 8 in old["schedule"] and receipt["step"]==8 and len(receipt["trace"])==8
            and receipt["registration_sha256"]==link["registration_sha256"]
            and receipt["checkpoint_sha256"]==CHECKPOINT and receipt["model_sha256"]==MODEL,
            "retained original step8 receipt")
    validate_spec(old["spec"],s,persistent=persistent)
    if persistent:
        from scripts.x369_persistent_transition import persistent_source_seal
        impl=persistent_source_seal(old["source"],src,root)
    else:
        check_source_delta(old["source"],src)
        impl=source_seal(root,src)
    core=Path(s["spv_forward"]["core_root"]).resolve(strict=True)
    execution_core=PERSISTENT_CACHE_CORE if persistent else CORE
    require(git(core,"rev-parse","HEAD").decode().strip()==execution_core
            and not git(core,"status","--porcelain","--untracked-files=no").strip(),"exact clean diagnostic core")
    return dict(schema=q["schema"],variant=q["variant"],registration_sha256=link["registration_sha256"],
        receipt_sha256=link["receipt_sha256"],original_spec_sha256=q["original_spec_sha256"],
        checkpoint_sha256=CHECKPOINT,original_source=ORIGINAL,implementation_head=impl,
        execution_source=src["head"],execution_core=execution_core,queue_policy=POLICY["policy"],
        same_learning_mathematics_claimed=True,physical_parity_paid=False)

def check_preflight(root,plan):
    p=root/"uninterrupted";reg=read(p/"registration.json")
    require(reg["spec"]==read(root/"uninterrupted.json") and sha(root/"uninterrupted.json")==plan["specs"]["uninterrupted"],
            "preflight registration")
    reg_sha=sha(p/"registration.json")
    for case in ("spv_model","spv_local"):
        q=read(p/f"preflight_000008_{case}.json");r=q["result"]
        require(q["case"]==case and q["step"]==8 and q["registration_sha256"]==reg_sha
                and q["model_before_sha256"]==MODEL and q["checkpoint_written"] is False and r["passed"] is True,
                "actual step8 preflight "+case)
        if case=="spv_model":
            require(all(r.get(k) is True for k in ("route_ids_exact","signs_exact","replay_bitwise",
                "retained_suffix_bitwise","retained_source_guard_bitwise","native_head_update_verified","coordinate_patch_verified")),
                "exact route/sign/native source admission")
        else:
            require(r["restored_bitwise"] is True and (not r["route_available"] or r["route_cut_verified"] is True),
                "local retained route admission")
    return {case:sha(p/f"preflight_000008_{case}.json") for case in ("spv_model","spv_local")}

def validate_child(s,spec,args,lease):
    import os
    variant=s["queue_transition"]["variant"];root=spec.parent;plan=read(root/"plan.json")
    require(spec==root/(variant+".json") and args.output.resolve()==root/variant
            and sha(spec)==plan["specs"][variant] and s["source_head"]==plan["source_head"]
            and (root/"run-start.json").is_file() and not (root/"result.json").exists(),
            "one-shot diagnostic plan and output")
    require(lease is not None and not failed_boot(lease.boot_id) and lease.device=="0000:01:00.0"
            and os.environ.get("X369_RADV_SHA256")==RADV and os.environ.get("X369_STAGE_TRACE")=="1"
            and os.environ.get("X369_TRANSITION_PLAN_SHA")==sha(root/"plan.json")
            and not os.environ.get("RADV_QUEUE_DISABLE"),"explicit diagnostic environment")
    require(args.objective=="ar" and args.method=="adaptive_unified" and args.resident_chunks==1,
            "single supervised diagnostic child")
    require(sha(root/"initial-bank-snapshot.json")==plan["initial_bank_snapshot_sha256"],"sealed initial bank manifest")
    raise ValueError("phase-isolation seal admits only the dedicated phase worker, not mixed-runtime children")
