"""Compare matched dense learning curves against independently pinned dev data.
No heldout selection, causal phase claim, or architecture equivalence claim.
"""
import argparse,json
from pathlib import Path
from scripts.x369_corpus_admission import digest,require,strict_json
from scripts.run_x369_ordered_campaign import exclusive_json
from scripts.train_lila_dense_gpu_smoke import deterministic_indices

def join(records,dev_sha,expected,nrows):
    require(expected and expected==sorted(set(expected)) and min(expected)>0 and nrows>0,"schedule")
    settings={};series={};initial={};draws={}
    common=None
    for training,evaluation,checkpoint_sha in records:
        s=training["settings"];t=training["end_step"]
        require(s["kind"]=="x369.matched-dense-corpus.v1" and
                s["heldout_selection"] is False and training["heldout_selection"] is False and
                training["release_admitted"] is False and t in expected and
                training["checkpoints_written"][-1]["sha256"]==checkpoint_sha and
                evaluation["checkpoint_sha256"]==checkpoint_sha and
                evaluation["schema"]=="x369.dense-corpus-eval.v1" and
                evaluation["ids_sha256"]==dev_sha and evaluation["training_steps"]==0 and
                evaluation["release_admitted"] is False,"training/eval binding")
        arm=s["arm"];seed=s["seed"]
        require(arm in ("fresh_off","fresh_on","warm_off","warm_on") and seed in (41,42,43),"arm")
        k=(arm,seed);family=(arm.split("_")[0],seed)
        shared={x:s[x] for x in ("teacher_sha256","train_tokens_sha256","config_sha256",
            "source","runtime","parameter_count","geometry_weight","batch","lr","grad_clip",
            "target_steps","save_every","optimizer_policy")}
        if common is None:common=shared
        require(common==shared and settings.setdefault(k,s)==s,"campaign settings changed")
        require(initial.setdefault(family,s["initial_model_sha256"])==s["initial_model_sha256"],
                "unmatched on/off initial state")
        trace=training["trace"]
        require(len(trace)==t and all(v["step"]==i+1 for i,v in enumerate(trace)),"trace continuity")
        for v in trace:
            expected_rows=deterministic_indices(nrows,s["batch"],v["step"],seed)
            require(v["row_indices"]==expected_rows,"training data order")
            q=(seed,v["step"]);val=v["target_tokens"]
            require(draws.setdefault(q,val)==val,"token budget mismatch")
        curve=series.setdefault(k,{})
        require(t not in curve,"duplicate checkpoint")
        curve[t]=dict(step=t,checkpoint_sha256=checkpoint_sha,
            cumulative_train_seconds=sum(v["train_step_seconds"] for v in trace),
            cumulative_target_tokens=sum(v["target_tokens"] for v in trace),
            train_ce=trace[-1]["train_loss_nats"],dev_ce=evaluation["ce_nats"],
            dev_top1=evaluation["top1_correct"],dev_target_tokens=evaluation["target_tokens"],
            layer_probes=evaluation["layer_probes"])
    out=[];comparisons=[]
    for seed in (41,42,43):
        for family in ("fresh","warm"):
            a=series.get((family+"_off",seed),{});b=series.get((family+"_on",seed),{})
            for t in sorted(a.keys()&b.keys()):
                x,y=a[t],b[t]
                require(x["dev_target_tokens"]==y["dev_target_tokens"],"dev token count")
                comparisons.append(dict(seed=seed,family=family,step=t,
                    on_minus_off_dev_ce=y["dev_ce"]-x["dev_ce"],
                    on_minus_off_train_seconds=y["cumulative_train_seconds"]-x["cumulative_train_seconds"]))
        for arm in ("fresh_off","fresh_on","warm_off","warm_on"):
            v=series.get((arm,seed),{})
            out.append(dict(arm=arm,seed=seed,missing_steps=[t for t in expected if t not in v],
                            records=[v[t] for t in sorted(v)]))
    return dict(schema="x369.matched-dense-summary.v1",dev_ids_sha256=dev_sha,
        expected_steps=expected,complete=all(not x["missing_steps"] for x in out),
        trajectories=out,paired_comparisons=comparisons,
        architecture_effect_identified=False,heldout_selection=False,release_admitted=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--selection-sha256",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();raw=a.selection.read_bytes()
    require(digest(raw)==a.selection_sha256,"selection identity")
    s=strict_json(raw);require(s["schema"]=="x369.matched-dense-summary-selection.v1","schema")
    records=[]
    for row in s["records"]:
        tr=Path(row["training"]).read_bytes();ev=Path(row["evaluation"]).read_bytes()
        require(digest(tr)==row["training_sha256"] and digest(ev)==row["evaluation_sha256"],"receipt digest")
        records.append((strict_json(tr),strict_json(ev),row["checkpoint_sha256"]))
    out=join(records,s["dev_ids_sha256"],s["expected_steps"],s["training_rows"])
    out["selection_sha256"]=a.selection_sha256
    exclusive_json(a.output,out)
if __name__=="__main__":main()
