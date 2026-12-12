"""Matched registered adaptive-vs-sham rechart assay, no model in supervisor.

Both complete training before either receives evaluation. Delegate all work
to the existing resident owner and audit. Hard child deadlines, exclusive
pair registration, durable attempt records; no cleanup or implicit resume
of partial artifacts. No automatic hyperparameter selection or promotion.
"""
import argparse,copy,json,math,os,time
from pathlib import Path

ARMS=("adaptive","sham")
OWNER="scripts.x369_resident_maze_campaign"


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False)


def validate_pair(adaptive,sham):
    """Match every manifest field except the intervention itself."""
    a,b=copy.deepcopy(adaptive),copy.deepcopy(sham)
    for mode,s in zip(ARMS,(a,b)):
        if (s.get("schema")!="x369.connectome-maze.v1" or s.get("carrier")!="compact" or
                s.get("learning")!="forward" or "objective_phases" in s or
                not s.get("train_schedule") or not s.get("evaluation_schedule") or
                "language_retention" not in s or
                s.get("objective_selection",{}).get("assessment_rechart",{}).get("mode")!=mode):
            raise ValueError("registered matched forward rechart and language retention")
        s["objective_selection"]["assessment_rechart"]["mode"]="matched"
    if canonical(a)!=canonical(b):raise ValueError("unmatched campaign manifest")
    return True


def next_action(ledgers,languages):
    # Do not use measured performance to schedule or select experiments.
    for mode in ARMS:
        if not ledgers[mode]["complete"]:return mode,"train",len(ledgers[mode]["records"])
    for mode in ARMS:
        if not ledgers[mode]["evaluation_complete"]:return mode,"evaluate",len(ledgers[mode]["records"])
    for mode in ARMS:
        for q in languages[mode]["milestones"]:
            if not q["complete"]:return mode,"language-evaluate",q["revision"]
    return None


def comparison(ledgers,languages,attempts):
    if next_action(ledgers,languages) is not None:raise ValueError("incomplete matched assay")
    x,y=(ledgers[m] for m in ARMS)
    if not x["initial_backbone_sha256"] or x["initial_backbone_sha256"]!=y["initial_backbone_sha256"]:
        raise ValueError("unmatched actual initial backbone")
    if len(x["records"])!=len(y["records"]):raise ValueError("unmatched trained episodes")
    if [(q["index"],q["split"]) for q in x["evaluations"]]!=[(q["index"],q["split"]) for q in y["evaluations"]]:
        raise ValueError("unmatched maze evaluations")
    result={}
    for mode in ARMS:
        l=ledgers[mode];lang=languages[mode]
        if not l["clean"] or not lang["complete"]:raise ValueError("unpaid matched arm")
        result[mode]=dict(manifest_sha=l["manifest_sha"],checkpoint_sha=l["latest_sha"],
            episodes=len(l["records"]),accepted_updates=l["accepted_updates"],
            criterion_changes=sum(q["assessment_rechart"]["changed"] for q in l["records"]),
            sampled_C_updates=sum(q["parameter"]=="core.C.values" and q["core_updated"] is True for q in l["records"]),
            source_cost=l["forward_source_cost"],resource=l["resource_totals"],
            maze={split:dict(count=len(rows),successes=sum(q["success"] for q in rows),
                         mean_efficiency=math.fsum(q["efficiency"] for q in rows)/len(rows) if rows else None)
                for split in ("dev","heldout") for rows in [[q for q in l["evaluations"] if q["split"]==split]]},
            language=lang["milestones"],child_seconds=math.fsum(q["seconds"] for q in attempts if q["arm"]==mode),
            failed_children=sum(q["status"]!="returned" for q in attempts if q["arm"]==mode))
    a,b=(result[m] for m in ARMS)
    for split in ("dev","heldout"):
        if not a["maze"][split]["count"] or not b["maze"][split]["count"]:raise ValueError("both evaluation splits required")
    am,bm=a["language"],b["language"]
    if [q["revision"] for q in am]!=[q["revision"] for q in bm] or any(
            q["target_tokens"]!=r["target_tokens"] for q,r in zip(am,bm)):
        raise ValueError("unmatched language coverage")
    if (am[0]["ce_nats"],am[0]["top1_correct"])!=(bm[0]["ce_nats"],bm[0]["top1_correct"]):
        raise ValueError("initial language evaluation mismatch")
    return dict(schema="x369.resident-rechart-pair.comparison.v1",arms=result,
        heldout_success_difference=a["maze"]["heldout"]["successes"]-b["maze"]["heldout"]["successes"],
        ce_retention_difference=am[-1]["ce_change_from_initial"]-bm[-1]["ce_change_from_initial"],
        child_seconds_difference=a["child_seconds"]-b["child_seconds"],
        source_cost_difference={k:a["source_cost"][k]-b["source_cost"][k] for k in a["source_cost"]},
        child_time_includes_model_setup_checkpoint_io_evaluation=True,
        supervisor_time_not_in_child_seconds=True,matched_declared_budget_not_equal_realized_work=True,
        statistical_superiority_claimed=False,semantic_authority=False,release_admitted=False)


def read_attempts(root,reg):
    starts=sorted(root.glob("start_*.json"));ends=sorted(root.glob("end_*.json"))
    if len(starts)!=len(ends):raise ValueError("unresolved child attempt; preserve and inspect")
    rows=[]
    for i,(p,q) in enumerate(zip(starts,ends),1):
        if p.name!=f"start_{i:06d}.json" or q.name!=f"end_{i:06d}.json":
            raise ValueError("attempt ledger gap")
        a,b=json.loads(p.read_bytes()),json.loads(q.read_bytes())
        if (a.get("sequence")!=i or a.get("arm") not in ARMS or
                a.get("manifest_sha")!=reg["manifests"][a["arm"]]["sha256"] or
                a.get("action") not in ("train","evaluate","language-evaluate") or
                b.get("start")!=a or b.get("status") not in ("returned","failed") or
                not math.isfinite(b["seconds"]) or b["seconds"]<0):
            raise ValueError("attempt identity")
        rows.append(dict(**a,seconds=b["seconds"],status=b["status"]))
    return rows


def run(a):
    from scripts.x369_p0_learner import child,run_lock
    from scripts.x369_plato_local import digest
    from scripts.run_x369_ordered_campaign import exclusive_json as write_json
    def exclusive_json(path,value):
        # Reuse the existing exclusive writer, then synchronize the file and
        # directory. A truncated record is not repaired or silently reused.
        write_json(path,value)
        with path.open("rb") as f:os.fsync(f.fileno())
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    from scripts.x369_audit_resident_maze_chain import audit,objective_selection
    from scripts.x369_resident_language_retention import audit_language
    from scripts.x369_egocentric_maze import Maze,validate_splits
    if not 0<a.timeout<=90 or not 1<=a.max_children<=128 or not 1<=a.max_episodes<=128:
        raise ValueError("bounded local pair invocation")
    manifests={m:getattr(a,m).resolve() for m in ARMS}
    hashes={m:getattr(a,m+"_sha") for m in ARMS}
    if manifests["adaptive"].parent!=manifests["sham"].parent or manifests["adaptive"]==manifests["sham"]:
        raise ValueError("same source base, distinct manifest files")
    def pinned_manifests():
        if any(digest(manifests[m])!=hashes[m] for m in ARMS):raise ValueError("manifest pin changed")
    pinned_manifests()
    specs={m:json.loads(manifests[m].read_bytes()) for m in ARMS}
    validate_pair(specs["adaptive"],specs["sham"])
    for s in specs.values():
        objective_selection(s)
        ms=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0)) for m in s["mazes"]]
        validate_splits(ms);indices=s["evaluation_schedule"]
        if (len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<len(ms) for i in indices) or
                {ms[i].split for i in indices}!={"dev","heldout"}):raise ValueError("both evaluation splits")
    root=a.directory.resolve()
    reg=dict(schema="x369.resident-rechart-pair.v1",manifests={m:dict(path=str(manifests[m]),sha256=hashes[m]) for m in ARMS},
             timeout=a.timeout,max_episodes=a.max_episodes)
    with run_lock(root):
        root.mkdir(parents=True,exist_ok=True);rp=root/"registration.json"
        if rp.exists():
            if json.loads(rp.read_bytes())!=reg:raise ValueError("pair registration changed")
        else:
            if any(root.iterdir()):raise ValueError("unregistered pair directory")
            exclusive_json(rp,reg)
        def state():
            pinned_manifests()
            ledgers={m:audit(manifests[m],hashes[m],root/m) for m in ARMS}
            if any(not l["clean"] for l in ledgers.values()):raise ValueError("partial training/evaluation artifact")
            if all(l["records"] for l in ledgers.values()) and len({l["initial_backbone_sha256"] for l in ledgers.values()})!=1:
                raise ValueError("unmatched actual initial backbone")
            languages={m:audit_language(specs[m],manifests[m].parent,root/m,hashes[m],ledgers[m])
                       for m in ARMS if ledgers[m]["complete"] and all(l["complete"] for l in ledgers.values())}
            return ledgers,languages
        attempts=read_attempts(root,reg)
        ledgers,languages=state()
        for _ in range(a.max_children):
            action=next_action(ledgers,languages)
            if action is None:break
            mode,kind,revision=action;l=ledgers[mode]
            args=[kind,"--manifest",manifests[mode],"--manifest-sha",hashes[mode],"--directory",root/mode,
                  "--max-episodes",a.max_episodes,"--soft-seconds",a.timeout*.8]
            if revision:args+=["--previous",root/mode/f"episode_{revision:06d}.pt","--previous-sha",l["records"][revision-1]["sha256"]]
            if kind=="language-evaluate":args+=["--final-sha",l["latest_sha"]]
            seq=len(attempts)+1
            start=dict(sequence=seq,arm=mode,action=kind,revision=revision,manifest_sha=hashes[mode])
            exclusive_json(root/f"start_{seq:06d}.json",start)
            tic=time.monotonic();status="failed"
            try:
                child(OWNER,args,a.timeout);status="returned"
            finally:
                elapsed=time.monotonic()-tic
                exclusive_json(root/f"end_{seq:06d}.json",dict(start=start,status=status,seconds=elapsed))
            attempts=read_attempts(root,reg)
            old=(ledgers,languages);ledgers,languages=state()
            if old==(ledgers,languages):break  # no progress, do not spin
        action=next_action(ledgers,languages)
        if action is None:
            result=comparison(ledgers,languages,attempts);out=root/"comparison.json"
            if out.exists():
                if json.loads(out.read_bytes())!=result:raise ValueError("comparison changed")
            else:exclusive_json(out,result)
        print(json.dumps(dict(status="complete" if action is None else "in_progress",next_action=action,
                             attempts=len(attempts),child_seconds=math.fsum(q["seconds"] for q in attempts)),allow_nan=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for m in ARMS:
        p.add_argument("--"+m,type=Path,required=True);p.add_argument("--"+m+"-sha",required=True)
    p.add_argument("--directory",type=Path,required=True)
    p.add_argument("--timeout",type=float,default=90.)
    p.add_argument("--max-episodes",type=int,default=1)
    p.add_argument("--max-children",type=int,default=2)
    run(p.parse_args())

if __name__=="__main__":main()
