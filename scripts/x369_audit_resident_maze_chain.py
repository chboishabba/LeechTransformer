"""Independent durable episode-chain audit; no GPU or model construction.
Hashes read actual checkpoint bytes. mmap opens metadata without
publishing a second model; no checkpoint mutation or orphan repair.
"""
import argparse,json,re,math
from pathlib import Path
import torch
from scripts.x369_plato_local import digest

def objective_plan(s):
    """Externally registered objective changes, never selected by heldout scores."""
    if "objective_phases" not in s:return []
    phases=s["objective_phases"]
    if type(phases) is not list or len(phases)<2:
        raise ValueError("at least two objective phases")
    end=0;out=[];previous=None
    for i,p in enumerate(phases):
        if (type(p) is not dict or set(p)!={"end","arm","process_weight"} or
                type(p["end"]) is not int or not end<p["end"]<=len(s["train_schedule"]) or
                p["arm"] not in ("baseline","answer_only","full_ooda","shuffled_feedback") or
                type(p["process_weight"]) not in (int,float) or
                not math.isfinite(p["process_weight"]) or p["process_weight"]<0 or
                (p["arm"] in ("baseline","answer_only") and p["process_weight"]!=0)):
            raise ValueError("objective phase declaration")
        objective=(p["arm"],p["process_weight"])
        if i==0 and p["arm"]!=s["arm"]:
            raise ValueError("initial arm")
        out.append(dict(phase=i,start=end+1,objective_changed=i>0 and objective!=previous,**p))
        end=p["end"];previous=objective
    if end!=len(s["train_schedule"]):raise ValueError("objective phases must cover schedule")
    return out


def phase_at(plan,revision):
    for phase in plan:
        if phase["start"]<=revision<=phase["end"]:return phase
    raise ValueError("revision outside objective plan")


def evaluation_path(directory,revision,index,plan):
    return directory/(f"eval_r{revision:06d}_{index:06d}.json" if plan
                      else f"eval_{index:06d}.json")


def phase_reset(plan,revision,learning):
    return bool(plan and learning=="adamw" and revision>1 and
                revision==phase_at(plan,revision)["start"])


def objective_selection(s):
    if "objective_selection" not in s:return None
    q=s["objective_selection"]
    if (s["learning"]!="forward" or "objective_phases" in s or type(q) is not dict or
            set(q) not in ({"candidates","assessment","assessment_schedule"},
                           {"candidates","assessment","assessment_schedule","assessment_rechart"})):
        raise ValueError("explicit forward-only objective selection")
    def valid(p):
        return (type(p) is dict and set(p)=={"arm","process_weight"} and
            p["arm"] in ("baseline","answer_only","full_ooda") and
            type(p["process_weight"]) in (int,float) and math.isfinite(p["process_weight"]) and
            p["process_weight"]>=0 and (p["arm"]=="full_ooda" or p["process_weight"]==0))
    cs=q["candidates"];schedule=q["assessment_schedule"]
    if (type(cs) is not list or not 2<=len(cs)<=4 or not all(valid(p) for p in cs) or
            len({(p["arm"],p["process_weight"]) for p in cs})!=len(cs) or
            not any(p["arm"]==s["arm"] for p in cs) or not valid(q["assessment"]) or
            type(schedule) is not list or len(schedule)!=len(s["train_schedule"])):
        raise ValueError("registered candidate and assessment policy")
    from scripts.x369_egocentric_maze import Maze,validate_rechart
    if "assessment_rechart" in q:
        validate_rechart(q["assessment_rechart"])
        if q["assessment"]!=dict(arm="baseline",process_weight=0):
            raise ValueError("initial baseline assessment required")
    ms=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0)) for m in s["mazes"]]
    for i,j in zip(s["train_schedule"],schedule):
        if (type(i) is not int or type(j) is not int or not 0<=i<len(ms) or not 0<=j<len(ms) or
                ms[i].split!="train" or ms[j].split!="train" or ms[i].family==ms[j].family or
                ms[i].fingerprint()==ms[j].fingerprint()):
            raise ValueError("separate assessment training family/layout")
    return q


def meta_cost(episode,policy,collective,index,expected_assessment=None):
    selection=episode["selection"];word=episode["trajectory"];other=episode["assessment_trajectory"]
    if (not word or not other or episode["assessment_index"]!=index or
            episode["assessment_objective"]!=(policy["assessment"] if expected_assessment is None else expected_assessment) or
            episode["trace_retained_after_revision"] is not False or
            selection["current_semantic_authority"] is not False or
            selection["outer_criterion_revised"] is not False or
            [q["objective"] for q in selection["candidates"]]!=policy["candidates"]):
        raise ValueError("objective selection scope")
    def loss(q):
        if q["target_tokens"]!=len(other) or not math.isfinite(q["loss"]):
            raise ValueError("outer objective word")
        return q["loss"]
    base=loss(selection["before"]);best=None;costs=[];calls=1
    for i,q in enumerate(selection["candidates"]):
        if q["trial"]["parameter"]!=episode["parameter"]:raise ValueError("single parameter selection")
        costs.append(forward_cost(dict(trial=q["trial"],trajectory=word,eligibility=q["eligibility"],
                    trace_retained_after_revision=False),collective))
        if (q["outer"] is not None)!=q["trial"]["accepted"]:raise ValueError("outer evaluation coverage")
        if q["outer"] is not None:
            v=loss(q["outer"]);calls+=1
            if v<base and (best is None or v<loss(selection["candidates"][best]["outer"])):best=i
    replay=selection["replay"]
    if (replay is not None)!=(best is not None) or selection["proposed_index"]!=best:
        raise ValueError("outer winner coverage")
    accepted=False
    if best is not None:
        calls+=1;loss(replay)
        accepted=replay==selection["candidates"][best]["outer"]
    if (selection["accepted"] is not accepted or selection["selected_index"]!=(best if accepted else None) or
            selection["outer_calls"]!=calls):
        raise ValueError("outer replay decision")
    out={k:sum(q[k] for q in costs) for k in costs[0]}
    out.update(experience_observations=len(word)+len(other),
        objective_observations=out["objective_observations"]+len(other)*calls,
        full_objective_calls=out["full_objective_calls"]+calls,
        winner_replay_calls=out["winner_replay_calls"]+int(replay is not None))
    return out


def forward_cost(episode,collective):
    trial=episode['trial'];word=len(episode['trajectory'])
    if not word or episode['trace_retained_after_revision'] is not False:
        raise ValueError('fixed word and discarded trace required')
    trials=trial['trials'];n=sum(t['changed'] is True for t in trials)
    if (not all(type(t['changed']) is bool for t in trials) or
            trial['baseline_source_calls']!=1 or trial['trial_source_calls']!=n or
            type(trial['full_source_replay']) is not bool or type(trial['accepted']) is not bool or
            trial['full_source_calls']!=1+n+int(trial['full_source_replay']) or
            trial['trial_suffix_blocks']!=0 or trial['joint_objective'] is not True or
            trial['target_tokens']!=word or trial['backward_calls']!=0 or
            not all(math.isfinite(trial[k]) for k in ('objective_before','objective_after')) or
            (trial['accepted'] and not trial['full_source_replay']) or
            (trial['objective_after']>=trial['objective_before'] if trial['accepted'] else
             trial['objective_after']!=trial['objective_before'])):
        raise ValueError('fixed word source evaluation accounting')
    extra=[t for t in trials if t['label'].startswith('collective:')]
    probe=trial.get('collective_probe')
    if collective:
        if (not isinstance(probe,dict) or probe['dimension']!=trial['subspace_dimension'] or
                len(extra)!=(8 if probe['dimension']==3 else 0) or
                len({t['label'] for t in extra})!=len(extra) or
                probe['attempted']!=len(extra) or
                probe['evaluated']!=sum(t['changed'] for t in extra)):
            raise ValueError('collective proposal accounting')
    elif probe is not None or extra:
        raise ValueError('unregistered collective probes')
    trace=episode['eligibility'];visits=0 if trace is None else trace['visits']
    if trace is not None and visits!=word:raise ValueError('eligibility word accounting')
    return dict(experience_observations=word,eligibility_observations=visits,
        objective_observations=word*trial['full_source_calls'],
        full_objective_calls=trial['full_source_calls'],
        winner_replay_calls=int(trial['full_source_replay']),
        collective_objective_calls=sum(t['changed'] for t in extra))


def audit(manifest,manifest_sha,directory):
    if digest(manifest)!=manifest_sha:raise ValueError("manifest identity")
    s=json.loads(manifest.read_bytes());schedule=s["train_schedule"]
    plan=objective_plan(s);meta=objective_selection(s)
    rechart=meta.get("assessment_rechart") if meta else None
    current_assessment=meta["assessment"] if meta else None
    if rechart:
        from scripts.x369_egocentric_maze import Maze,replay_word,assessment_decision
        mazes=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0)) for m in s["mazes"]]
    files=sorted(directory.glob("episode_*.pt"))
    parent=None;rows=[];accepted=0;initial_backbone_sha=None
    track_language="language_retention" in s
    collective=s.get("collective_proposals",False)
    if type(collective) is not bool or (collective and s["learning"]!="forward"):
        raise ValueError("registered collective policy")
    for i,p in enumerate(files,1):
        if i>len(schedule) or p.name!=f"episode_{i:06d}.pt":raise ValueError("episode chain gap")
        h=digest(p)
        cp=torch.load(p,map_location="cpu",weights_only=True,mmap=True)
        if (cp["schema"]!="x369.connectome-resident.v1" or cp["manifest_sha"]!=manifest_sha
                or cp["revision"]!=i or cp["index"]!=schedule[i-1] or cp["parent_sha"]!=parent
                or cp["learning"]!=s["learning"] or cp["control"]!=s.get("initialization_control","source")
                or cp["source_calibration_scope"]!="initialization_only"
                or cp["current_source_fidelity_certified"] is not False
                or not accepted<=cp["accepted_updates"]<=accepted+1):
            raise ValueError("checkpoint ledger mismatch")
        episode=cp["episode"];resource=cp["resource"]
        if track_language:
            init=cp.get("initial_backbone_sha256");current=cp.get("backbone_sha256")
            if any(not isinstance(h,str) or re.fullmatch("[0-9a-f]{64}",h) is None for h in (init,current)):
                raise ValueError("retained backbone digest")
            if initial_backbone_sha is None:initial_backbone_sha=init
            if initial_backbone_sha!=init:raise ValueError("changed initial backbone digest")
        phase=phase_at(plan,i) if plan else None
        if plan and (cp.get("objective_phase")!=phase or episode["arm"]!=phase["arm"] or
                cp.get("optimizer_reset") is not phase_reset(plan,i,s["learning"])):
            raise ValueError("objective phase checkpoint identity")
        if (not math.isfinite(resource["episode_seconds"]) or resource["episode_seconds"]<0 or
                any(type(resource[k]) is not int or resource[k]<0 for k in ("peak_allocated","peak_reserved"))):
            raise ValueError("episode resource accounting")
        cost=None
        if s["learning"]=="forward":
            if meta:
                j=meta["assessment_schedule"][i-1]
                if rechart:
                    # Replay both experienced words on the independent deterministic world.
                    score_keys=("success","steps","optimal_steps","efficiency","collisions","looks","revisits","unique_positions")
                    replay_word(mazes[schedule[i-1]],episode["trajectory"],
                        {k:episode[k] for k in score_keys},s["max_steps"])
                    evidence=replay_word(mazes[j],episode["assessment_trajectory"],episode["assessment_score"],s["max_steps"])
                    decision=assessment_decision(rechart,current_assessment,evidence)
                    if episode.get("assessment_rechart")!=decision:raise ValueError("rechart source/history identity")
                    current_assessment=decision["chosen"]
                elif "assessment_rechart" in episode:raise ValueError("unregistered rechart")
                cost=meta_cost(episode,meta,collective,j,current_assessment)
                accepted_now=episode["selection"]["accepted"]
                if rechart and episode.get("core_updated") is not (accepted_now and episode["parameter"].startswith("core.")):
                    raise ValueError("actual selected core update receipt")
            else:
                cost=forward_cost(episode,collective);accepted_now=episode["trial"]["accepted"]
            if cp["accepted_updates"]-accepted!=int(accepted_now):
                raise ValueError("accepted update count")
        accepted=cp["accepted_updates"]
        if (s["learning"]=="forward" and cp["optimizer"] is not None) or (s["learning"]=="adamw" and cp["optimizer"] is None):
            raise ValueError("optimizer ledger")
        rows.append(dict(revision=i,sha256=h,bytes=p.stat().st_size,
            source_cost=cost,resource=resource,success=episode["success"],steps=episode["steps"],
            efficiency=episode["efficiency"],objective_phase=phase,
            objective_selected=episode["selection"]["selected_index"] if meta else None,
            backbone_sha256=cp.get("backbone_sha256") if track_language else None,
            assessment_rechart=episode.get("assessment_rechart") if rechart else None,
            parameter=episode.get("parameter") if meta else (episode.get("trial") or {}).get("parameter"),
            core_updated=episode.get("core_updated")))
        parent=h;del cp
    partials=sorted(p.name for p in directory.glob("*.partial"))
    evaluations=[]
    milestones=[p["end"] for p in plan] if plan else [len(schedule)]
    for revision in milestones:
        for index in s["evaluation_schedule"]:
            path=evaluation_path(directory,revision,index,plan)
            if not path.exists():continue
            q=json.loads(path.read_bytes());split=s["mazes"][index]["split"]
            if (len(rows)!=len(schedule) or q["checkpoint_sha"]!=rows[revision-1]["sha256"] or
                    q["manifest_sha"]!=manifest_sha or q["index"]!=index or q["split"]!=split or
                    split not in ("dev","heldout") or q["learning"] is not False or
                    q["donor_assisted"] is not False or
                    q["control"]!=s.get("initialization_control","source") or
                    (plan and (q.get("revision")!=revision or q.get("final_checkpoint_sha")!=parent))):
                raise ValueError("evaluation identity")
            result=dict(index=index,split=split,success=q["success"],steps=q["steps"],
                        efficiency=q["efficiency"])
            if plan:result["revision"]=revision
            evaluations.append(result)
    phase_results=[]
    if plan:
        for phase in plan:
            stage=[q for q in evaluations if q["revision"]==phase["end"]]
            paid=[row for row in rows if phase["start"]<=row["revision"]<=phase["end"]]
            phase_results.append(dict(phase=phase,complete=len(stage)==len(s["evaluation_schedule"]),
                training_episodes=len(paid),episode_seconds=sum(row["resource"]["episode_seconds"] for row in paid),
                forward_source_cost={k:sum(row["source_cost"][k] for row in paid) for k in paid[0]["source_cost"]} if paid and s["learning"]=="forward" else None,
                by_split={split:dict(count=len(group),successes=sum(q["success"] for q in group),
                    mean_efficiency=sum(q["efficiency"] for q in group)/len(group) if group else None)
                    for split in ("dev","heldout") for group in [[q for q in stage if q["split"]==split]]}))
    totals=None
    if s["learning"]=="forward":
        totals={k:sum(row["source_cost"][k] for row in rows) for k in
            ("experience_observations","eligibility_observations","objective_observations",
             "full_objective_calls","winner_replay_calls","collective_objective_calls")}
    return dict(schema="x369.connectome-resident.audit.v1",manifest_sha=manifest_sha,
        collective_proposals=collective,forward_source_cost=totals,
        resource_totals=dict(episode_seconds=sum(row["resource"]["episode_seconds"] for row in rows),
            max_peak_allocated=max((row["resource"]["peak_allocated"] for row in rows),default=0),
            max_peak_reserved=max((row["resource"]["peak_reserved"] for row in rows),default=0)),
        objective_phases=phase_results,evaluations=evaluations,
        evaluation_complete=len(evaluations)==len(milestones)*len(s["evaluation_schedule"]),
        initial_backbone_sha256=initial_backbone_sha,current_assessment=current_assessment,
        records=rows,latest_sha=parent,complete=len(rows)==len(schedule),
        partial_artifacts=partials,clean=not partials,accepted_updates=accepted)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--directory",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--language",action="store_true")
    a=p.parse_args();r=audit(a.manifest,a.manifest_sha,a.directory)
    if a.language:
        from scripts.x369_resident_language_retention import audit_language
        r["language_retention"]=audit_language(json.loads(a.manifest.read_bytes()),a.manifest.parent,
            a.directory,a.manifest_sha,r)
    with a.output.open("x") as f:json.dump(r,f,allow_nan=False,indent=2)
    print(json.dumps(dict(revisions=len(r["records"]),complete=r["complete"],clean=r["clean"])))
    if not r["clean"]:raise SystemExit(1)

if __name__=="__main__":main()
