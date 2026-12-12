"""Independent durable episode-chain audit; no GPU or model construction.
Hashes read actual checkpoint bytes. mmap opens metadata without
publishing a second model; no checkpoint mutation or orphan repair.
"""
import argparse,json,re,math
from pathlib import Path
import torch
from scripts.x369_plato_local import digest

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
    files=sorted(directory.glob("episode_*.pt"))
    parent=None;rows=[];accepted=0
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
        if (not math.isfinite(resource["episode_seconds"]) or resource["episode_seconds"]<0 or
                any(type(resource[k]) is not int or resource[k]<0 for k in ("peak_allocated","peak_reserved"))):
            raise ValueError("episode resource accounting")
        cost=None
        if s["learning"]=="forward":
            cost=forward_cost(episode,collective)
            if cp["accepted_updates"]-accepted!=int(episode["trial"]["accepted"]):
                raise ValueError("accepted update count")
        accepted=cp["accepted_updates"]
        if (s["learning"]=="forward" and cp["optimizer"] is not None) or (s["learning"]=="adamw" and cp["optimizer"] is None):
            raise ValueError("optimizer ledger")
        rows.append(dict(revision=i,sha256=h,bytes=p.stat().st_size,
            source_cost=cost,resource=resource,success=episode["success"],steps=episode["steps"],
            efficiency=episode["efficiency"]))
        parent=h;del cp
    partials=sorted(p.name for p in directory.glob("*.partial"))
    evaluations=[]
    for index in s["evaluation_schedule"]:
        path=directory/f"eval_{index:06d}.json"
        if not path.exists():continue
        q=json.loads(path.read_bytes());split=s["mazes"][index]["split"]
        if (len(rows)!=len(schedule) or q["checkpoint_sha"]!=parent or q["manifest_sha"]!=manifest_sha or
                q["index"]!=index or q["split"]!=split or split not in ("dev","heldout") or
                q["learning"] is not False or q["donor_assisted"] is not False or
                q["control"]!=s.get("initialization_control","source")):
            raise ValueError("evaluation identity")
        evaluations.append(dict(index=index,split=split,success=q["success"],steps=q["steps"],
                                efficiency=q["efficiency"]))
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
        evaluations=evaluations,evaluation_complete=len(evaluations)==len(s["evaluation_schedule"]),
        records=rows,latest_sha=parent,complete=len(rows)==len(schedule),
        partial_artifacts=partials,clean=not partials,accepted_updates=accepted)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--directory",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();r=audit(a.manifest,a.manifest_sha,a.directory)
    with a.output.open("x") as f:json.dump(r,f,allow_nan=False,indent=2)
    print(json.dumps(dict(revisions=len(r["records"]),complete=r["complete"],clean=r["clean"])))
    if not r["clean"]:raise SystemExit(1)

if __name__=="__main__":main()
