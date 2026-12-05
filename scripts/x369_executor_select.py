"""Gate F throughput admission using actual disposable native learning.

No score-based model selection, no CPU model fallback, no heldout.
All candidate specifications bind the same original warm bytes and
deterministic sampler. Every candidate child retains the <=90s deadline.
"""
import copy,json,math,os,subprocess,sys,time
from pathlib import Path
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256 as sha
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.x369_source_acceptance import source_identity
from scripts.x369_p0_learner import run_lock
ROOT=Path(__file__).resolve().parents[1]

def select_execution(base,root,*,batches,modes,chunk,minimum,timeout,clock_budget,
                     gpu_reserved_cap,prefix,rounds,sigma,eval_rows,resident_forward=None,spv_forward=None,spv_tiles=None,spv_port_modes=None):
    from models.x369_fixed_recurrent_executor import MODES
    require(batches and len(batches)==len(set(batches)) and all(type(b) is int and b>=1 for b in batches)
        and modes and len(modes)==len(set(modes)) and all(m in MODES for m in modes)
        and type(chunk) is int and chunk>=1 and math.isfinite(minimum) and minimum>0
        and 0<clock_budget<=timeout<=90 and type(gpu_reserved_cap) is int and gpu_reserved_cap>0,
        "explicit execution selection budget")
    require("continuation" not in base,"fresh warm execution selection")
    from models.x369_resident_forward import policy
    resident=policy({"resident_forward":resident_forward})
    from models.x369_spv_model import policy as spv_policy
    spv=spv_policy({"spv_forward":spv_forward})
    require(spv is None or resident is None,"one resident backend per candidate")
    tiles=tuple(spv_tiles or ([spv["tile_tokens"]] if spv is not None and "tile_tokens" in spv else [None]))
    require(len(set(tiles))==len(tiles) and (tiles==(None,) or (spv is not None and spv.get("kind")=="resident_ar_consumer_cut_v2" and all(type(t) is int and 1<=t<=512 for t in tiles))),"explicit resident tile candidates")
    ports=tuple(spv_port_modes or ([spv.get("port_mode","serial")] if spv is not None and spv["kind"]=="resident_ar_consumer_cut_v2" else [None]))
    require(len(ports)==len(set(ports)) and (ports==(None,) or (spv is not None and spv["kind"]=="resident_ar_consumer_cut_v2" and all(p in ("serial","parallel2") for p in ports))),"explicit selected-port candidates")
    method="adamw" if resident is None and spv is None else "adaptive_unified"
    require(resident is None or "source" not in modes,"resident selection needs fixed executor")
    source_identity(ROOT,base["source_head"])
    root=Path(root).resolve()
    with run_lock(root):
        root.mkdir(parents=True,exist_ok=True)
        plan=dict(schema="x369.execution-selection.v1",base=base,batches=list(batches),modes=list(modes),
            chunk=chunk,minimum=minimum,timeout=timeout,clock_budget=clock_budget,
            gpu_reserved_cap=gpu_reserved_cap,prefix=prefix,rounds=rounds,sigma=sigma,eval_rows=eval_rows,
            method=method,resident_forward=resident,spv_forward=spv,spv_tiles=list(tiles),spv_port_modes=list(ports))
        pp=root/"plan.json"
        if pp.exists():require(strict_json(pp.read_bytes())==plan,"execution probe plan changed")
        else:exclusive_json(pp,plan)
        def child(label,case,sp,d):
            # The existing learner owns the actual optimizer, source
            # loading, forward/backward, sampler and receipt publication.
            # One immutable outcome per case; no hidden retry.
            out=root/f"{label}_{case}_attempt.json"
            rp=d/f"preflight_000000_{case}.json"
            if out.exists():
                q=strict_json(out.read_bytes())
                require(q["spec_sha256"]==sha(sp) and q["case"]==case,"attempt identity")
                if q["status"]=="complete":
                    require(rp.is_file() and q["receipt_sha256"]==sha(rp),"attempt receipt changed")
                if os.environ.get("X369_STOP_ON_CHILD_FAILURE")=="1":require(q["status"]=="complete","prior failed child preserved; stop")
                return q
            cmd=[sys.executable,"-m","scripts.x369_geometric_p0","preflight",
                 "--spec",str(sp),"--output",str(d),"--method",method,"--objective","ar",
                 "--prefix",str(prefix),"--rounds",str(rounds),"--sigma",str(sigma),
                 "--eval-rows",str(eval_rows),"--preflight-case",case]
            tic=time.perf_counter();status="complete";error=None
            from scripts.x369_device_lease import check_available,supervised_run
            check_available()
            try:supervised_run(cmd,cwd=ROOT,timeout=timeout)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                status="timeout" if isinstance(exc,subprocess.TimeoutExpired) else "failed"
                error=type(exc).__name__
            elapsed=time.perf_counter()-tic
            if status=="complete":require(rp.is_file(),"complete probe needs receipt")
            q=dict(case=case,status=status,error=error,elapsed_seconds=elapsed,spec_sha256=sha(sp),
                receipt_sha256=sha(rp) if status=="complete" else None)
            exclusive_json(out,q)
            if status!="complete":check_available()
            if os.environ.get("X369_STOP_ON_CHILD_FAILURE")=="1":require(status=="complete","failed child preserved; stop")
            return q
        def receipt(sp,d,case):
            rp=d/f"preflight_000000_{case}.json";mp=d/"registration.json"
            q=strict_json(rp.read_bytes());reg=strict_json(mp.read_bytes())
            require(reg["spec"]==strict_json(sp.read_bytes()) and q["registration_sha256"]==sha(mp)
                and q["model_before_sha256"]==reg["initial_model_sha256"] and q["case"]==case
                and q["step"]==0 and q["method"]==method and q["checkpoint_written"] is False,
                "actual execution probe registration")
            return q,reg
        candidates=[];initial=None
        for batch in batches:
            for mode,tile,port_mode in ((mode,tile,port_mode) for mode in modes for tile in tiles for port_mode in ports):
                label=f"b{batch}_{mode}"+(f"_t{tile}" if tile is not None else "")+(f"_{port_mode}" if port_mode is not None else "");sp=root/f"{label}.json";d=root/label
                spec=copy.deepcopy(base)
                for k in ("checkpoint_retention","campaign_milestones","min_training_tok_s","joint_secant",
                          "optimizer_control","adamw_fibre","sparse_credit","resident_forward","spv_forward"):
                    spec.pop(k,None)
                spec.update(steps=chunk,chunk_steps=chunk,batch=batch,recurrent_executor=mode,
                    route_metric="source_euclidean")
                if resident is not None:
                    spec.update(resident_forward=resident,route_metric="fisher384",joint_secant=True)
                if spv is not None:
                    candidate=dict(spv)
                    if tile is not None:candidate["tile_tokens"]=tile
                    if port_mode is not None:candidate["port_mode"]=port_mode
                    spec.update(spv_forward=candidate,joint_secant=candidate["kind"]=="resident_ar_v1")
                if sp.exists():require(strict_json(sp.read_bytes())==spec,"candidate spec changed")
                else:exclusive_json(sp,spec)
                a=child(label,"registered_update",sp,d)
                q=dict(label=label,batch=batch,mode=mode,spv_tile_tokens=tile,spv_port_mode=port_mode,attempt=a,eligible=False,spv_source_attempt=None)
                if a["status"]=="complete":
                    r,reg=receipt(sp,d,"registered_update")
                    model=reg["initial_model_sha256"]
                    if initial is None:initial=model
                    require(initial==model,"execution candidates must share actual initial model")
                    trace=r["result"]["trace"]
                    require(r["result"]["actual_registered_dispatch"] is True
                        and r["result"]["first_chunk_end"]==chunk
                        and [v["step"] for v in trace]==list(range(1,chunk+1)),
                        "complete actual candidate chunk")
                    if resident is not None:
                        require(all(v["backward_calls"]==0 for v in trace) and
                            any(o["replays"]>0 for v in trace for o in v["resident_forward"]),
                            "actual resident candidate execution")
                    secs=sum(v["seconds"] for v in trace);tokens=sum(v["target_tokens"] for v in trace)
                    reserved=max(v["peak_reserved_bytes"] for v in trace)
                    if spv is not None:
                        require(all(v["backward_calls"]==0 and v["native_executed_segments"]>0 for v in trace),"actual native updates")
                        reserved=max(reserved,max(v["spv_forward"]["combined_peak_bytes"] for v in trace))
                    actual_update=any(v.get("accepted",False) and v.get("parameter_delta_norm",0)>0 for v in trace)
                    if spv is not None and spv["kind"]=="resident_ar_consumer_cut_v2":
                        require(chunk>=8 and chunk%8==0 and all(v["schedule"]=="alternating_head_consumer_cut_v2" for v in trace)
                            and any(v["native_head_updates"]>0 for v in trace) and any(v["native_proposal"]["kind"] in ("native","geometric") for v in trace)
                            and (not trace[0]["native_proposal"]["final_affine_available"] or any(v["native_proposal"]["kind"]=="retained_final_affine" for v in trace))
                            and (not trace[0]["native_proposal"]["final_route_available"] or any(v["native_proposal"]["kind"]=="retained_route_credit" for v in trace)),
                            "all available consumer-cut visits must be timed")
                    rate=tokens/max(secs,1e-12)
                    q.update(target_tokens=tokens,inner_seconds=secs,target_tokens_per_second=rate,
                        paid_child_target_tokens_per_second=tokens/max(a["elapsed_seconds"],1e-12),
                        accepted_updates=sum(bool(v.get("accepted",False) and v.get("parameter_delta_norm",0)>0) for v in trace),
                        peak_reserved_bytes=reserved,initial_model_sha256=model,
                        actual_parameter_update=actual_update,
                        eligible=rate>=minimum and reserved<=gpu_reserved_cap and a["elapsed_seconds"]<=clock_budget
                            and (spv is None or spv["kind"]!="resident_ar_consumer_cut_v2" or actual_update))
                candidates.append(q)
                print(json.dumps(dict(status="execution_candidate",**q),allow_nan=False),flush=True)
        ranked=sorted((q for q in candidates if q["eligible"]),
            key=lambda q:(-q["target_tokens_per_second"],q["peak_reserved_bytes"],q["label"]))
        selected=None
        for q in ranked:
            label=q["label"];sp=root/f"{label}.json";d=root/label
            if spv is not None:
                # A disposable update pays its actual per-step source
                # guards; no checkpoint can be published. Do expensive
                # full source/rollback admissions only after throughput.
                proof=child(label,"spv_model",sp,d);q["spv_source_attempt"]=proof
                if proof["status"]!="complete":continue
                rr,_=receipt(sp,d,"spv_model")
                require(rr["result"]["passed"] and rr["result"]["retained_suffix_bitwise"]
                    and (spv["kind"]!="resident_ar_consumer_cut_v2" or (rr["result"]["native_head_update_verified"] and rr["result"]["coordinate_patch_verified"])),"resident suffix and head ownership admission")
            if spv is not None and spv["kind"]=="resident_ar_consumer_cut_v2":
                a=child(label,"spv_local",sp,d);q["local_attempt"]=a
                if a["status"]!="complete":continue
                l,_=receipt(sp,d,"spv_local");rr=l["result"]
                require(rr["passed"] and rr["restored_bitwise"] and (not rr["route_available"] or rr["route_cut_verified"]),"actual local cut parity")
            if q["mode"]!="source" and spv is None:
                a=child(label,"executor_parity",sp,d);q["parity_attempt"]=a
                if a["status"]!="complete":continue
                r,_=receipt(sp,d,"executor_parity")
                require(r["result"]["passed"] is True and r["result"]["mode"]==q["mode"]
                    and r["result"]["batch"]==q["batch"],"actual execution parity")
                if resident is not None:require(r["result"]["resident_forward"]["passed"] is True,"resident parity")
                q["parity_receipt_sha256"]=a["receipt_sha256"]
            selected=q;break
        report=dict(schema="x369.execution-selection.report.v1",plan_sha256=sha(pp),candidates=candidates,
            selected=selected,method=method,resident_forward=resident,spv_forward=spv,selection_basis="actual target throughput subject to reserved VRAM, child clock and numerical parity",
            model_selection_used=False,checkpoint_publication_clock_measured=False,
            sustained_throughput_certified=False,release_admitted=False)
        out=root/"result.json"
        if out.exists():require(strict_json(out.read_bytes())==report,"execution result changed")
        else:exclusive_json(out,report)
        source_identity(ROOT,base["source_head"])
        require(selected is not None,"no admitted execution candidate; no sustained run prepared")
        return report
