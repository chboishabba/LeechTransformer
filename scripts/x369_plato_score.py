"""Functional scoring and dev-only selection for the local Plato pilot.

Attribution: Cheng/Liu/Yau/Ré, Plato's Key, Stanford 2026-11-25.
This is a strict local answer-prefix metric, not their original scorer
or dark-memory screening. Scores retain denominators and coverage.
"""
import argparse,json,re,unicodedata
from fractions import Fraction
from pathlib import Path
import torch
from scripts.x369_plato_intervention import Fact,validate_facts
from scripts.x369_plato_local import digest,pinned,atomic_save


def normalize(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())


def correct(text,answer):
    t,a=normalize(text),normalize(answer)
    # Exact normalized prefix, with a word boundary. No substring or
    # fuzzy matching, and no model-as-judge.
    return bool(a and (t==a or (t.startswith(a) and
                               not (t[len(a)].isalnum() or t[len(a)]=="_"))))


def score_rows(rows):
    if not rows:raise ValueError("empty cohort")
    n=len(rows[0]["individual"])
    if n<1 or any(len(r["individual"])!=n or len(r["donor_baselines"])!=n for r in rows):
        raise ValueError("same donor cohort required")
    # All-donors-known intersection, plus the full cohort, separately.
    def summarize(rs):
        d=len(rs)
        counts={k:sum(correct(r[k],r["target"]) for r in rs)
                for k in ("baseline","patched","selfswap","shuffled")}
        counts["individual"]=[sum(correct(r["individual"][i],r["target"]) for r in rs) for i in range(n)]
        counts["oracle_individual"]=sum(any(correct(x,r["target"]) for x in r["individual"]) for r in rs)
        return dict(denominator=d,correct=counts)
    eligible=[r for r in rows if correct(r["recipient_donor_baseline"],r["target"])
              and all(correct(x,r["target"]) for x in r["donor_baselines"])]
    donor_known=[r for r in rows if any(correct(x,r["target"]) for x in r["donor_baselines"])]
    # Not Stanford dark memory: recipient missed one ordinary prompt.
    recipient_missed=[r for r in donor_known if not correct(r["recipient_donor_baseline"],r["target"])]
    bank_result=None
    if any(r.get("bank") for r in rows):
        from scripts.x369_plato_bounds import finite_key_ceiling
        labels=[(b["index"],b["kind"]) for b in rows[0]["bank"]]
        if not labels or len(set(labels))!=len(labels) or any([(b["index"],b["kind"]) for b in r["bank"]]!=labels for r in rows):
            raise ValueError("same finite bank required on all demands")
        table=torch.tensor([[correct(b["text"],r["target"]) for b in r["bank"]] for r in rows],dtype=torch.bool)
        bank_result=finite_key_ceiling(table)
        bank_result["labels"]=labels
    return dict(finite_bank=bank_result,all=summarize(rows),all_known=summarize(eligible),
                recipient_single_prompt_missed=summarize(recipient_missed),
                metric="nfkc_casefold_answer_prefix",original_dark_memory_screen=False)


def score(spec,base):
    facts=[Fact(**f) for f in json.loads(pinned(base,spec["facts"]).read_bytes())]
    validate_facts(facts)
    split=spec["split"]
    if split not in ("dev","heldout"):raise ValueError("evaluation split")
    standalone=spec.get("standalone",False)
    rows={}
    source=None
    for ref in spec["shards"]:
        shard=torch.load(pinned(base,ref),map_location="cpu",weights_only=True)
        if (shard["schema"]!="x369.plato-shard.v1" or shard["action"]!=("standalone" if standalone else "evaluate")
            or (not standalone and shard["fit_sha256"]!=spec["fit_sha256"])
            or shard["manifest_sha256"]!=spec["evaluation_manifest_sha256"]
            or shard["facts_sha256"]!=spec["facts"]["sha256"]):
            raise ValueError("evaluation shard identity")
        if source is None:source=shard["source"]
        elif source!=shard["source"]:raise ValueError("mixed source shards")
        if [r["index"] for r in shard["rows"]]!=list(range(shard["start"],shard["stop"])):
            raise ValueError("shard row coverage")
        for r in shard["rows"]:
            if standalone:
                i=r["index"]
                if not 0<=i<len(facts) or i in rows or facts[i].split!=split or r["target"]!=facts[i].answer:
                    raise ValueError("standalone fact identity")
                rows[i]=r
                continue
            i,j=r["index"],r["donor_index"]
            if not 0<=i<len(facts) or not 0<=j<len(facts) or i in rows:
                raise ValueError("duplicate or invalid index")
            a,b=facts[i],facts[j]
            if a.split!=split or b.split!=split or a.relation!=b.relation or a.subject==b.subject or a.answer==b.answer or r["target"]!=b.answer:
                raise ValueError("wrong fact/target")
            rows[i]=r
    if set(rows)!={i for i,f in enumerate(facts) if f.split==split}:
        raise ValueError("incomplete split")
    if standalone:
        return dict(schema="x369.plato-standalone-score.v1",split=split,
                    facts_sha256=spec["facts"]["sha256"],source=source,
                    denominator=len(rows),correct=sum(correct(r["completion"],r["target"]) for r in rows.values()),
                    metric="nfkc_casefold_answer_prefix",teacher_inference=False,intervention=False)
    cohort=[(i,rows[i]["donor_index"]) for i in sorted(rows)]
    return dict(schema="x369.plato-score.v1",split=split,facts_sha256=spec["facts"]["sha256"],
                fit_sha256=spec["fit_sha256"],cohort=cohort,
                **score_rows([rows[i] for i in sorted(rows)]))


def select(candidates):
    if not candidates:raise ValueError("no dev candidates")
    ids=set()
    first=candidates[0]
    for c in candidates:
        if (c["schema"]!="x369.plato-score.v1" or c["split"]!="dev" or
            c["facts_sha256"]!=first["facts_sha256"] or c["cohort"]!=first["cohort"] or
            c["fit_sha256"] in ids or c["all"]["denominator"]<=0):
            raise ValueError("distinct candidates, identical dev cohort required")
        ids.add(c["fit_sha256"])
    # Full common cohort, not candidate-specific eligibility denominators.
    best=min(candidates,key=lambda c:(-Fraction(c["all"]["correct"]["patched"],c["all"]["denominator"]),c["fit_sha256"]))
    return dict(schema="x369.plato-selection.v1",facts_sha256=first["facts_sha256"],
                selected_fit_sha256=best["fit_sha256"],selection_split="dev",
                candidates=[dict(fit_sha256=c["fit_sha256"],score=c["all"]) for c in candidates])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["score","select"])
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    spec=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if a.action=="score":out=score(spec,base)
    else:out=select([torch.load(pinned(base,r),map_location="cpu",weights_only=True) for r in spec["scores"]])
    atomic_save(a.output,out)
    print(json.dumps(out,ensure_ascii=False))

if __name__=="__main__":main()
