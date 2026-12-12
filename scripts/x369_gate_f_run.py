"""Sustained Gate F coordinator over the existing registered learner.

One admitted common warm spec; separate immutable optimizer variants.
No automatic tuning, no historical deletion, no heldout, no CPU model
fallback. Every native child retains the existing <=90s deadline.
"""
import argparse,copy,json,math,shutil
from pathlib import Path
from types import SimpleNamespace
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
from scripts.x369_geometric_p0 import segment_schedule,chain
from scripts.x369_geometric_campaign import advance,report,audit_inputs
from scripts.x369_checkpoint_retention import planned_payload_budget
from scripts.x369_p0_learner import run_lock
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.x369_source_acceptance import source_identity
ROOT=Path(__file__).resolve().parents[1]

def arm_specs(base,chunk,baseline_steps,repair_steps,checkpoint_bytes,reserve_bytes,
              *,euclidean=False,muon_lr=None,parity_steps=2,resident_forward=None,spv_forward=None):
    require(type(chunk) is int and chunk>0 and 2<=repair_steps<=baseline_steps
        and repair_steps%chunk==0 and 2<=parity_steps<=32 and parity_steps%2==0,
        "shared checkpoint cadence and parity horizon")
    require("continuation" not in base and base["initialization"]=="warm"
        and not any(k in base for k in ("paired_training","plato_keys","moment_retrieval","stream_training_window")),
        "ordinary admitted warm AR source")
    common=copy.deepcopy(base)
    for k in ("checkpoint_retention","campaign_milestones","joint_secant","optimizer_control",
              "adamw_fibre","sparse_credit","route_metric","resident_forward","spv_forward"):
        common.pop(k,None)
    shared=[t for t in (64,128,256,512) if t<repair_steps and t%chunk==0]+[repair_steps]
    baseline=sorted(set(shared+[t for t in (512,) if repair_steps<t<baseline_steps and t%chunk==0]+[baseline_steps]))
    variants=[("adamw","ar_adamw",baseline_steps,baseline,{"route_metric":"source_euclidean"}),
              ("fisher_joint","ar_adaptive_unified",repair_steps,shared,
               {"route_metric":"fisher384","joint_secant":True})]
    if spv_forward is not None:
        variants.insert(0,("spv_adaptive","ar_adaptive_unified",repair_steps,shared,
            {"route_metric":"source_euclidean","joint_secant":spv_forward["kind"]=="resident_ar_v1","spv_forward":copy.deepcopy(spv_forward)}))
    if euclidean:variants.append(("adaptive_euclidean","ar_adaptive_unified",repair_steps,shared,
                                  {"route_metric":"source_euclidean"}))
    if muon_lr is not None:
        require(math.isfinite(muon_lr) and muon_lr>0,"explicit Muon LR")
        variants.append(("muon","ar_adamw",repair_steps,shared,
                         {"route_metric":"source_euclidean","optimizer_control":{"kind":"muon","muon_lr":muon_lr}}))
    result={}
    for label,arm,steps,milestones,settings in variants:
        spec=copy.deepcopy(common);spec.update(settings)
        if resident_forward is not None and arm=="ar_adaptive_unified" and label!="spv_adaptive":
            require(spec.get("recurrent_executor","source")!="source","resident requires fixed executor")
            spec["resident_forward"]=copy.deepcopy(resident_forward)
        require(set(milestones)<=set(segment_schedule(0,steps,chunk)),"actual milestone boundaries")
        spec.update(steps=steps,chunk_steps=chunk,campaign_milestones=milestones,
            checkpoint_retention=dict(kind="milestone_latest_v1",anchors=milestones,
                reserve_bytes=reserve_bytes,max_checkpoint_bytes=checkpoint_bytes))
        result[label]=dict(arm=arm,spec=spec,long_steps=sorted(set([0,repair_steps,steps])),
            parity_steps=parity_steps)
    return result

def prepare(a):
    from scripts.x369_p0_active import admission
    s=strict_json(a.spec.read_bytes())
    rebind=getattr(a,"rebind_source_head",None)
    if rebind is not None:
        require(s["initialization"]=="warm" and "continuation" not in s,"explicit fresh warm source rebind only")
        s["source_head"]=rebind
    source_identity(ROOT,s["source_head"])
    # The common spec is prepared by the existing receipt-bound warm corpus
    # owner. Here we rebind exact bytes for child specs in other directories.
    paths=admission(s,a.spec.resolve().parent)
    for k,v in paths.items():s[k]=dict(s[k],path=str(v))
    if s.get("evaluation_plan") is not None:
        p=(a.spec.resolve().parent/s["evaluation_plan"]["path"]).resolve(strict=True)
        require(sha(p)==s["evaluation_plan"]["sha256"],"evaluation plan identity")
        s["evaluation_plan"]=dict(s["evaluation_plan"],path=str(p))
    require(8<a.long_tokens<=256 and a.checkpoint_mib>0 and a.reserve_gib>=0
        and 0<a.timeout<=90 and a.prefix>=0 and a.rounds>0 and a.eval_rows>0
        and math.isfinite(a.sigma) and a.sigma>0,"registered run policy")
    if a.batch is not None:
        require(type(a.batch) is int and a.batch>0,"explicit batch size")
        s["batch"]=a.batch
    s["recurrent_executor"]=a.executor
    require(math.isfinite(a.min_training_tok_s) and a.min_training_tok_s>=900.,
        "P0 sustained learning floor is at least 900 target tok/s")
    s["min_training_tok_s"]=a.min_training_tok_s
    resident=None
    if a.resident_forward:
        require(a.gpu_reserved_cap_mib>0,"resident VRAM budget")
        resident=dict(kind="hip_graph_v1",reserved_cap_bytes=a.gpu_reserved_cap_mib*1024**2)
        if a.resident_tile is not None:
            require(type(a.resident_tile) is int and a.resident_tile>0,"positive resident tile")
            resident["tile_tokens"]=a.resident_tile
    else:require(a.resident_tile is None,"resident tile requires --resident-forward")
    s.pop("resident_forward",None);s.pop("spv_forward",None)
    spv=None
    if a.spv_core_root is not None or a.spv_core_head is not None:
        from models.x369_spv_model import policy
        require(a.spv_core_root is not None and a.spv_core_head is not None
            and a.spv_allocation_mib>0 and resident is None and (a.select_execution or a.batch is not None),
            "pinned SPIR-V source, explicit or measured batch and budget")
        spv_raw=dict(kind="resident_ar_consumer_cut_v2",
            core_root=str(a.spv_core_root.resolve(strict=True)),core_head=a.spv_core_head,
            device_index=a.spv_device_index,allocation_bytes=a.spv_allocation_mib*1024**2,
            combined_budget_bytes=a.gpu_reserved_cap_mib*1024**2,tile_tokens=getattr(a,"spv_tile",16),port_mode=getattr(a,"spv_port_mode","parallel2"))
        if getattr(a,"queue_diagnostic",False):
            require(a.batch==64 and a.select_execution and a.candidate_batch is None
                and a.candidate_mode in (None,["factored_bmm"])
                and getattr(a,"candidate_spv_tile",None) in (None,[16])
                and getattr(a,"candidate_spv_port_mode",None) in (None,["parallel2"]),
                "fixed B64/T16/parallel2 diagnostic, no alternate execution search")
            spv_raw["queue_diagnostic"]=dict(policy="graphics_compute_required",fence_timeout_ns=1_000_000_000)
        spv=policy({"spv_forward":spv_raw})
        require(a.chunk>=8 and a.chunk%8==0 and a.parity_steps>=8 and a.parity_steps%8==0,
            "consumer cut admission and resume must cover head, final-affine, relative route and family visits")
        from models.x369_spv_recurrence import core_module
        core_module(spv["core_root"],spv["core_head"])
    require(not getattr(a,"queue_diagnostic",False) or spv is not None,"queue diagnostic requires pinned native SPIR-V")
    root=a.output.resolve();selection=None
    host_only=getattr(a,"host_only",False)
    if host_only:require(a.select_execution and spv is not None,"host-only readiness requires selected SPIR-V registration")
    if a.select_execution:
        from scripts.x369_executor_select import select_execution
        require(not root.exists() and (a.batch is None or a.candidate_batch is None),
            "fresh execution-selection root and unambiguous batch candidates")
        batches=a.candidate_batch or ([a.batch] if a.batch is not None else ([16,32,64] if spv is not None else [2,4,8]))
        modes=a.candidate_mode or (["factored_bmm"] if spv is not None else ["factored_bmm","packed_bmm"])
        probe_root=root.with_name(root.name+".execution")
        probe_root.mkdir(parents=True,exist_ok=True)
        if spv is not None:
            from scripts.x369_shader_admission import validate
            shader_receipt=probe_root/"shader_admission.json"
            # Revalidate toolchain and actual shader bytes even on restart.
            shader_result=dict(validate(),source_head=s["source_head"],core_head=spv["core_head"])
            if shader_receipt.exists():require(strict_json(shader_receipt.read_bytes())==shader_result,"shader admission changed")
            else:exclusive_json(shader_receipt,shader_result)
            source_gate(probe_root,{"source_head":s["source_head"]},"spv",("tests.test_x369_spv_model","tests.test_x369_startup","tests.test_x369_parallel2_contract"))
            source_gate(probe_root,{"source_head":s["source_head"]},"lifecycle",("tests.test_x369_bounded_supervision","tests.test_x369_gfx803_observer","tests.test_x369_fourier_credit","tests.test_x369_stage_trace"))
            import numpy as np
            train=np.load(s["train_ids"]["path"],mmap_mode="r",allow_pickle=False)
            require(all(type(b) is int and 1<=b<=len(train) for b in batches),
                f"candidate batches {batches} require distinct admitted training rows; available={len(train)}")
            audit_spec=probe_root/"input_spec.json"
            if audit_spec.exists():require(strict_json(audit_spec.read_bytes())==s,"input audit spec identity")
            else:exclusive_json(audit_spec,s)
            audit_inputs(SimpleNamespace(spec=audit_spec,startup_memory=spv))
        if host_only:
            source_gate(probe_root,{"source_head":s["source_head"]},"common",("tests.test_x369_gate_f_readiness",
                "tests.test_x369_gate_f","tests.test_x369_campaign_reporting","tests.test_x369_runtime_metrics",
                "tests.test_x369_fixed_recurrent_executor","tests.test_x369_resident_forward","tests.test_x369_streamed_dust"))
            from scripts.x369_device_lease import kernel_cursor
            from scripts.x369_gfx803_observer import pinned_source
            require(a.gfx803_observer_root is not None and a.gfx803_observer_head is not None,"pinned passive observer required")
            collector=pinned_source(a.gfx803_observer_root,a.gfx803_observer_head)
            import hashlib
            print(json.dumps(dict(status="host_readiness_complete",source_head=s["source_head"],
                observer_sha256=hashlib.sha256(collector).hexdigest(),kernel_cursor=kernel_cursor(),
                gpu_children_started=0,release_admitted=False)),flush=True)
            return
        evidence=select_execution(s,probe_root,batches=batches,modes=modes,chunk=a.chunk,
            minimum=a.min_training_tok_s,timeout=a.timeout,clock_budget=a.planning_clock,
            gpu_reserved_cap=a.gpu_reserved_cap_mib*1024**2,prefix=a.prefix,rounds=a.rounds,
            sigma=a.sigma,eval_rows=a.eval_rows,resident_forward=resident,spv_forward=spv,
            spv_tiles=([getattr(a,"spv_tile",16)] if spv is not None else None) if not getattr(a,"candidate_spv_tile",None) else a.candidate_spv_tile,
            spv_port_modes=getattr(a,"candidate_spv_port_mode",None))
        choice=evidence["selected"]
        s.update(batch=choice["batch"],recurrent_executor=choice["mode"])
        if spv is not None:
            spv["tile_tokens"]=choice["spv_tile_tokens"];spv["port_mode"]=choice["spv_port_mode"]
        selection=dict(path=str(probe_root/"result.json"),sha256=sha(probe_root/"result.json"))
    else:
        require(a.candidate_batch is None and a.candidate_mode is None and not getattr(a,"candidate_spv_tile",None) and not getattr(a,"candidate_spv_port_mode",None),"candidate search requires explicit --select-execution")
    s["eval_batch"]=a.eval_batch if a.eval_batch is not None else min(s["batch"],a.eval_rows)
    require(type(s["eval_batch"]) is int and 1<=s["eval_batch"]<=a.eval_rows,"dev batch within shard")
    max_bytes=a.checkpoint_mib*1024**2;reserve=a.reserve_gib*1024**3
    variants=arm_specs(s,a.chunk,a.baseline_steps,a.repair_steps,max_bytes,reserve,
        euclidean=a.euclidean,muon_lr=a.muon_lr,parity_steps=a.parity_steps,resident_forward=resident,spv_forward=spv)
    # All parity payloads retained (one uninterrupted and two split files).
    # One active nonanchor and publication allowance per arm; conservative.
    counts=sum(planned_payload_budget(len(v["spec"]["campaign_milestones"]),1,max_bytes,0)["max_simultaneous_payloads"]+3
               for v in variants.values())
    need=counts*max_bytes+reserve
    parent=root
    while not parent.exists():parent=parent.parent
    require(shutil.disk_usage(parent).free>=need,"combined campaign and parity payload allowance")
    with run_lock(root):
        root.mkdir(parents=True,exist_ok=False)
        entries={}
        for label,v in variants.items():
            sp=root/f"{label}.json";exclusive_json(sp,v["spec"])
            entries[label]=dict(arm=v["arm"],spec_sha256=sha(sp),long_steps=v["long_steps"],
                parity_steps=v["parity_steps"])
        exclusive_json(root/"gate_f.json",dict(schema="x369.gate-f-run.v1",source_head=s["source_head"],
            common_spec_sha256=sha(a.spec),explicit_fresh_source_rebind=rebind,arms=entries,arm_order=list(entries),prefix=a.prefix,rounds=a.rounds,sigma=a.sigma,
            eval_rows=a.eval_rows,timeout=a.timeout,long_tokens=a.long_tokens,
            payload_allowance_bytes=need,checkpoint_retention_explicit=True,
            execution_selection=selection,heldout_opened=False))
    print(json.dumps(dict(output=str(root),variants=list(entries),payload_allowance_bytes=need,
        training_started=False),allow_nan=False))

def load(root):
    m=strict_json((root/"gate_f.json").read_bytes())
    require(m["schema"]=="x369.gate-f-run.v1","Gate F plan")
    source_identity(ROOT,m["source_head"])
    order=m.get("arm_order",sorted(m["arms"],key=lambda k:(k!="spv_adaptive",k)))
    require(len(order)==len(m["arms"]) and set(order)==set(m["arms"]),"explicit arm order")
    m["arm_order"]=order
    chosen=None
    if m.get("execution_selection") is not None:
        ref=m["execution_selection"];p=Path(ref["path"])
        require(sha(p)==ref["sha256"],"execution-selection evidence")
        chosen=strict_json(p.read_bytes())["selected"]
        require(chosen is not None,"execution selection paid")
    for label,v in m["arms"].items():
        sp=root/f"{label}.json"
        require(sha(sp)==v["spec_sha256"],"variant spec identity")
        if chosen is not None:
            s=strict_json(sp.read_bytes())
            require(s["batch"]==chosen["batch"] and s["recurrent_executor"]==chosen["mode"],
                "registered execution selection")
            if s.get("spv_forward") is not None and s["spv_forward"]["kind"]=="resident_ar_consumer_cut_v2":
                require(s["spv_forward"]["tile_tokens"]==chosen["spv_tile_tokens"] and s["spv_forward"].get("port_mode","serial")==chosen.get("spv_port_mode","serial"),"registered recurrent tile and port selection")
    return m

def args_for(root,m,label,v,chunks):
    return SimpleNamespace(spec=root/f"{label}.json",output=root/label,arm=[v["arm"]],
        prefix=m["prefix"],rounds=m["rounds"],sigma=m["sigma"],eval_rows=m["eval_rows"],workers=2,
        chunks=chunks,every=1,timeout=m["timeout"],language_quality=True,baseline_only=False,
        preflight=False,registered_update_preflight=True,long_generation_tokens=m["long_tokens"],
        long_generation_step=v["long_steps"])

def source_gate(root,m,name,modules):
    """Small local regression gate; not a GPU performance claim."""
    import subprocess,sys,time
    p=root/f"source_gate_{name}.json"
    expected=dict(source_head=m["source_head"],modules=list(modules),passed=True)
    if p.exists():
        q=strict_json(p.read_bytes())
        require(all(q[k]==v for k,v in expected.items()),"source regression receipt identity")
        return
    tic=time.perf_counter()
    for module in modules:
        subprocess.run([sys.executable,"-m","unittest",module],cwd=ROOT,check=True,timeout=90)
    exclusive_json(p,dict(expected,elapsed_seconds=time.perf_counter()-tic))

def run(a):
    from scripts.x369_resume_parity import run as parity
    root=a.output.resolve();require(1<=a.chunks<=100,"bounded supervisor rounds")
    with run_lock(root):
        m=load(root)
        source_gate(root,m,"common",("tests.test_x369_gate_f_readiness",
            "tests.test_x369_gate_f","tests.test_x369_campaign_reporting",
            "tests.test_x369_runtime_metrics","tests.test_x369_fixed_recurrent_executor",
            "tests.test_x369_resident_forward","tests.test_x369_streamed_dust"))
        # Actual input audit before any native training. Every arm has
        # the same source assets; audit the baseline only.
        audit_path=root/"input_audit.json"
        if not audit_path.exists():
            audit_inputs(SimpleNamespace(spec=root/"adamw.json"))
            exclusive_json(audit_path,dict(spec_sha256=m["arms"]["adamw"]["spec_sha256"],
                source_head=m["source_head"],passed=True))
        else:require(strict_json(audit_path.read_bytes())==dict(spec_sha256=m["arms"]["adamw"]["spec_sha256"],
                source_head=m["source_head"],passed=True),"input audit identity")
        # Each arm pays its own resume gate before training. A failed
        # experimental arm cannot block the primary competency trajectory.
        import subprocess
        failures=[];failed=set();completed=set();progress={}
        independent_forward=any(any(strict_json((root/f"{label}.json").read_bytes()).get(k) is not None
            for k in ("resident_forward","spv_forward")) for label in m["arms"])
        admission_only=getattr(a,"admission_only",False)
        primary_only=getattr(a,"primary_only",False) or admission_only
        order=m["arm_order"][:1] if primary_only else m["arm_order"]
        while True:
            for label in order:
                v=m["arms"][label]
                if label in failed or label in completed:continue
                try:
                    if label in ("fisher_joint","adaptive_euclidean"):
                        source_gate(root,m,"adaptive",("tests.test_x369_adaptive_forward","tests.test_x369_route_geometry384"))
                    out=root/f"parity_{label}";sp=root/f"{label}.json";rp=out/"result.json"
                    if label=="spv_adaptive":
                        import sys
                        source_gate(root,m,"spv",("tests.test_x369_spv_model","tests.test_x369_startup"))
                        # Use the actual production registration and its
                        # immutable preflight receipts, not a second proof
                        # directory that would repeat the same full shader tests.
                        if not rp.exists() or admission_only:
                            args=args_for(root,m,label,v,1);args.preflight_only=True
                            advance(args)
                    if not rp.exists():
                        parity(SimpleNamespace(spec=sp,output=out,method=v["arm"].split("_",1)[1],objective="ar",
                            steps=v["parity_steps"],split=v["parity_steps"]//2,prefix=m["prefix"],rounds=m["rounds"],
                            sigma=m["sigma"],eval_rows=m["eval_rows"],timeout=m["timeout"]))
                    r=strict_json(rp.read_bytes())
                    require(r["passed"] is True and r["plan"]["spec_sha256"]==v["spec_sha256"]
                        and r["plan"]["source_head"]==m["source_head"],"native parity admission")
                    cap=strict_json(sp.read_bytes())["checkpoint_retention"]["max_checkpoint_bytes"]
                    require(all(p.stat().st_size<=cap for p in out.glob("*/step_*.pt")),
                        "actual parity payload exceeds registered checkpoint allowance")
                    if admission_only:
                        print(json.dumps(dict(status="primary_admission_complete",arm=label,source_head=m["source_head"],
                            parity_receipt_sha256=sha(rp),sustained_training_started=False,release_admitted=False)),flush=True)
                        return
                    advance(args_for(root,m,label,v,a.chunks))
                    d=root/label/v["arm"];reg=strict_json((d/"registration.json").read_bytes())
                    cursor=chain(d,reg)[0];progress[label]=cursor
                    if cursor==reg["schedule"][-1]:completed.add(label)
                except (ValueError,RuntimeError,subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                    failure=dict(status="arm_unpaid",arm=label,error_type=type(exc).__name__,error=str(exc)[:2000])
                    print(json.dumps(failure,allow_nan=False),flush=True)
                    # A requested whole-resident run is the P0 owner.
                    # Never silently spend the sustained budget on its
                    # controls when the resident source is unpaid.
                    from scripts.x369_device_lease import check_available
                    check_available()
                    if label=="spv_adaptive" or (label=="adamw" and not independent_forward):raise
                    failures.append(failure);failed.add(label)

            print(json.dumps(dict(status="gate_f_round",progress=progress,
                completed=sorted(completed),failed=sorted(failed)),allow_nan=False),flush=True)
            if not getattr(a,"until_complete",False) or len(completed|failed)==len(order):break
        print(json.dumps(dict(status="partial" if failures else "complete" if len(completed)==len(order) else "advanced",
            progress=progress,failed_arms=failures,release_admitted=False),allow_nan=False),flush=True)

def compare(a):
    from scripts.x369_gate_f_compare import compare_reports
    root=a.output.resolve()
    with run_lock(root):
        m=load(root);items=[]
        for label,v in m["arms"].items():
            if not (root/label/"campaign.json").exists():continue
            q=report(SimpleNamespace(spec=root/f"{label}.json",output=root/label),emit=False)
            if v["arm"] in q.get("language_quality",{}).get("curves",{}) and q["language_quality"]["curves"][v["arm"]]:
                items.append((label,q,v["arm"]))
        q=compare_reports(items,a.target_fraction)
        q["missing_arms"]=sorted(set(m["arms"])-{v[0] for v in items})
        print(json.dumps(q,allow_nan=False))

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="action",required=True)
    q=s.add_parser("prepare")
    q.add_argument("--spec",type=Path,required=True);q.add_argument("--output",type=Path,required=True)
    q.add_argument("--rebind-source-head",help="explicit fresh registration of existing admitted warm assets at clean new source head")
    q.add_argument("--chunk",type=int,required=True);q.add_argument("--checkpoint-mib",type=int,required=True)
    q.add_argument("--executor",choices=("source","packed_bmm","masked_linear","factored_bmm"),default="factored_bmm")
    q.add_argument("--batch",type=int,help="explicit same-batch fresh registration across arms")
    q.add_argument("--eval-batch",type=int,help="explicit AR dev batch within shard")
    q.add_argument("--min-training-tok-s",type=float,default=900.,
        help="actual first registered training chunk must pay this engineering floor")
    q.add_argument("--spv-core-root",type=Path);q.add_argument("--spv-core-head")
    q.add_argument("--spv-device-index",type=int,default=0);q.add_argument("--spv-allocation-mib",type=int,default=2048)
    q.add_argument("--spv-tile",type=int,default=16);q.add_argument("--candidate-spv-tile",type=int,action="append")
    q.add_argument("--spv-port-mode",choices=("serial","parallel2"),default="parallel2")
    q.add_argument("--queue-diagnostic",action="store_true",help="fresh separately registered graphics+compute diagnostic; never original checkpoint continuation")
    q.add_argument("--candidate-spv-port-mode",choices=("serial","parallel2"),action="append")
    q.add_argument("--resident-forward",action="store_true",help="opt-in native HIP graph recurrence for forward-only arms")
    q.add_argument("--resident-tile",type=int,help="optional reusable graph tile; exact live history across tiles")
    q.add_argument("--select-execution",action="store_true",
        help="actual native disposable batch/backend admission before preparing sustained variants")
    q.add_argument("--candidate-batch",action="append",type=int)
    q.add_argument("--candidate-mode",action="append",choices=("source","packed_bmm","masked_linear","factored_bmm"))
    q.add_argument("--gpu-reserved-cap-mib",type=int,default=7168)
    q.add_argument("--planning-clock",type=float,default=70.)
    q.add_argument("--reserve-gib",type=int,default=4);q.add_argument("--baseline-steps",type=int,default=1000)
    q.add_argument("--repair-steps",type=int,default=256);q.add_argument("--euclidean",action="store_true")
    q.add_argument("--muon-lr",type=float);q.add_argument("--parity-steps",type=int,default=8)
    q.add_argument("--prefix",type=int,default=32);q.add_argument("--rounds",type=int,default=4)
    q.add_argument("--sigma",type=float,default=.001);q.add_argument("--eval-rows",type=int,default=4)
    q.add_argument("--timeout",type=float,default=90);q.add_argument("--long-tokens",type=int,default=64)
    q=s.add_parser("advance");q.add_argument("--output",type=Path,required=True);q.add_argument("--chunks",type=int,default=32);q.add_argument("--until-complete",action="store_true")
    q.add_argument("--primary-only",action="store_true",help="run only first registered primary arm")
    q.add_argument("--admission-only",action="store_true",help="pay primary source and resume admission, no sustained training")
    q=s.add_parser("compare");q.add_argument("--output",type=Path,required=True);q.add_argument("--target-fraction",type=float,default=.1)
    for name in ("prepare","advance"):
        z=s.choices[name]
        z.add_argument("--gfx803-observer-root",type=Path)
        z.add_argument("--gfx803-observer-head")
        z.add_argument("--gfx803-observer-seconds",type=int,default=3600)
        z.add_argument("--gfx803-observer-output",type=Path)
    s.choices["prepare"].add_argument("--host-only",action="store_true",
        help="run source, shader, input and journal readiness without GPU children")
    a=p.parse_args()
    fn={"prepare":prepare,"advance":run,"compare":compare}[a.action]
    if a.action=="compare" or getattr(a,"host_only",False):
        fn(a);return
    if not any(getattr(a,k,None) is not None for k in ("gfx803_observer_root","gfx803_observer_head","gfx803_observer_output")):
        fn(a);return
    require(all(getattr(a,k,None) is not None for k in ("gfx803_observer_root","gfx803_observer_head","gfx803_observer_output")),
        "pinned observer checkout/head and independent local output required")
    from scripts import x369_device_lease as lease
    from scripts.x369_gfx803_observer import passive_observation
    obs=SimpleNamespace(output=a.gfx803_observer_output.resolve(),
        gfx803_observer_root=a.gfx803_observer_root,gfx803_observer_head=a.gfx803_observer_head,
        gfx803_observer_seconds=a.gfx803_observer_seconds)
    identity=sha(a.spec if a.action=="prepare" else a.output/"gate_f.json")
    with passive_observation(obs,identity):
        lease.GATE_OBSERVER=obs._gfx803_observer
        try:fn(a)
        finally:lease.GATE_OBSERVER=None
if __name__=="__main__":main()
