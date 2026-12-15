"""Gate F scientific comparison of actual authenticated campaign reports.

No interpolation, no selection of final test data, no claim that missing
child/supervisor time is zero. Same source/weights/corpus/sampler required.
"""
import argparse,json,math
from pathlib import Path

def milestone_clock(root,campaign_sha,reg,arms):
    from scripts.x369_corpus_admission import require,strict_json
    events={name:[] for name in arms}
    for p in sorted((root/"runtime").glob("attempt_*_start.json")):
        s=strict_json(p.read_bytes())
        require(s["campaign_sha256"]==campaign_sha and s["arm"] in events
            and type(s.get("target_step")) is int and s["target_step"] in reg["milestones"]+reg["schedule"],
            "milestone clock identity")
        finish=p.with_name(p.name.replace("_start.json","_finish.json"))
        q=strict_json(finish.read_bytes()) if finish.exists() else None
        if q is not None:
            require(all(q[k]==v for k,v in s.items()) and q["status"] in ("complete","failed","timeout","interrupted")
                and math.isfinite(q["elapsed_seconds"]) and q["elapsed_seconds"]>=0,"child clock finish")
        events[s["arm"]].append((s,q))
    out={}
    for name,a in arms.items():
        if "development" not in a:continue
        points=[]
        for d in sorted(a["development"],key=lambda v:v["identity"]["step"]):
            if d["identity"]["objective"]!="ar":continue
            t=d["identity"]["step"];eligible=[(s,q) for s,q in events[name] if s["target_step"]<=t]
            completed=[s for s,q in eligible if q is not None and q["status"]=="complete"]
            training={s["target_step"] for s in completed if s["action"]=="train"}
            dev={s["target_step"] for s in completed if s["action"] in ("quality_eval","quality_eval_v2")}
            expect_train={v for v in reg["schedule"] if v<=t}
            expect_dev={v for v in reg["milestones"] if v<=t}
            missing=[v for v in a["missing_generation"]+a["missing_assays"] if v["step"]<=t]
            complete=(expect_train<=training and expect_dev<=dev and not missing and all(q is not None for s,q in eligible))
            by={}
            for s,q in eligible:
                if q is not None:by[s["action"]]=by.get(s["action"],0.)+q["elapsed_seconds"]
            points.append(dict(step=t,observed_child_seconds=sum(by.values()),
                complete=complete,by_action=by,unclosed_attempts=sum(q is None for s,q in eligible),
                missing_training_steps=sorted(expect_train-training),missing_dev_steps=sorted(expect_dev-dev),
                missing_assays=missing))
        out[name]=points
    return dict(arms=out,scope="observed child elapsed time through milestone including failed attempts, load/eval/persistence; excludes supervisor overhead and unrecorded downtime")

def compare_reports(items,target_fraction=.1,allow_attention_change=False):
    from scripts.x369_corpus_admission import require
    require(len(items)>=2 and 0<target_fraction<1,"comparison inputs")
    ids={};curves={};policies={};clock_scopes={}
    for label,report,arm in items:
        require(label not in ids and report["heldout_opened"] is False and arm in report["match_identity"]
            and arm in report["language_quality"]["curves"],"authenticated AR comparison arm")
        identity=dict(report["match_identity"][arm]);policies[label]=dict(identity.pop("comparison_policy"))
        attention=identity["initial_attention"]
        if allow_attention_change:identity.pop("initial_attention")
        ids[label]=identity
        policies[label]["attention_mode"]=attention
        scope=dict(milestones=report["campaign"]["milestones"],generation=report["campaign"].get("generation_plan"),
            quality_version=report["campaign"].get("quality_version"))
        clock_scopes[label]=scope
        clocks={q["step"]:q for q in report.get("milestone_clock",{}).get("arms",{}).get(arm,[])}
        curve=[]
        for p in report["language_quality"]["curves"][arm]:
            q=dict(p);c=clocks.get(q["step"])
            q["milestone_clock"]=c
            q["ce_reduction_per_observed_child_hour"]=(q.get("ce_reduction_from_baseline",0.)*3600/c["observed_child_seconds"]
                if c is not None and c["complete"] and c["observed_child_seconds"]>0 else None)
            curve.append(q)
        require(bool(curve) and curve[0]["step"]==identity["start"],"complete common baseline")
        curves[label]=curve
    first=next(iter(ids.values()))
    require(all(x==first for x in ids.values()),"unmatched initial model, source, corpus, sampler or runtime")
    if not allow_attention_change:
        baseline=next(iter(curves.values()))[0]
        require(all(c[0]["dev_target_tokens"]==baseline["dev_target_tokens"]
            and c[0]["dev_ce_nats"]==baseline["dev_ce_nats"] for c in curves.values()),
            "unmatched baseline consumer")
    by={}
    for name,curve in curves.items():
        for q in curve:
            key=(q["step"],q["segment_target_tokens"],q["dev_target_tokens"])
            by.setdefault(key,{})[name]=q
    def scope_at(name,t):
        scope=clock_scopes[name];g=scope["generation"]
        if g is not None:
            g=dict(g)
            if "long_steps" in g:g["long_steps"]=[s for s in g["long_steps"] if s<=t]
        return dict(milestones=[s for s in scope["milestones"] if s<=t],generation=g,
            quality_version=scope["quality_version"])
    matched=[]
    for k,v in sorted(by.items()):
        if len(v)<2:continue
        scopes=[scope_at(name,k[0]) for name in v]
        matched.append(dict(step=k[0],targets=k[1],dev_targets=k[2],arms=v,
            same_assay_policy_through_step=all(s==scopes[0] for s in scopes)))
    target=-math.log1p(-target_fraction)
    crossings={}
    for name,c in curves.items():
        hits=[p for p in c if p.get("ce_reduction_from_baseline",0.)>=target]
        crossings[name]=hits[0] if hits else None
    # Actual quality observations at the latest paid point at/before a
    # shared child-time budget, never interpolated or extrapolated.
    paid={name:[p for p in c if p["milestone_clock"] is not None and p["milestone_clock"]["complete"]]
          for name,c in curves.items()}
    budgets=sorted({p["milestone_clock"]["observed_child_seconds"] for c in paid.values() for p in c})
    time_matches=[]
    for b in budgets:
        row={}
        for name,c in paid.items():
            eligible=[p for p in c if p["milestone_clock"]["observed_child_seconds"]<=b]
            # No carrying last result beyond its observed horizon.
            if eligible and b<=c[-1]["milestone_clock"]["observed_child_seconds"]:row[name]=eligible[-1]
        if len(row)>1:time_matches.append(dict(budget_observed_child_seconds=b,arms=row))
    return dict(schema="x369.gate-f-comparison.v1",identity=first,policies=policies,clock_scopes=clock_scopes,
        curves=curves,matched_exposure=matched,matched_observed_time=time_matches,
        target_perplexity_reduction_fraction=target_fraction,first_observed_threshold=crossings,
        same_assay_clock_policy=all(x==next(iter(clock_scopes.values())) for x in clock_scopes.values()),
        cross_attention_consumer_change_allowed=allow_attention_change,interpolated=False,
        heldout_opened=False,release_admitted=False)

def main():
    from types import SimpleNamespace
    from scripts.x369_geometric_campaign import report
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",action="append",nargs=4,metavar=("LABEL","SPEC","OUTPUT","ARM"),required=True)
    p.add_argument("--target-fraction",type=float,default=.1)
    p.add_argument("--allow-attention-change",action="store_true")
    a=p.parse_args()
    items=[(label,report(SimpleNamespace(spec=Path(spec),output=Path(out)),emit=False),arm)
        for label,spec,out,arm in a.campaign]
    print(json.dumps(compare_reports(items,a.target_fraction,a.allow_attention_change),allow_nan=False))
if __name__=="__main__":main()
