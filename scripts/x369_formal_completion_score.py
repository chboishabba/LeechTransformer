"""Independent exact-match diagnostic. No candidate execution or proof promotion."""
import argparse,json
from pathlib import Path
from scripts.x369_corpus_admission import digest,require,strict_json
from scripts.x369_formal_completion import canonical,candidate_source
from scripts.x369_translate_paired_checkpoint import exclusive

def score(prompts,refs,candidate):
    require(prompts["schema"]=="x369.formal-completion-prompts.v1" and
            refs["schema"]=="x369.formal-completion-private.v1" and
            candidate["schema"]=="x369.formal-causal-completion.v1","schema")
    require(refs["prompts_sha256"]==digest(canonical(prompts))==
            candidate["prompts_sha256"],"prompt identity")
    c=candidate["candidate"]
    tasks=[t for t in prompts["tasks"] if t["id"]==c["id"]]
    keys=[r for r in refs["references"] if r["id"]==c["id"]]
    require(len(tasks)==len(keys)==1,"unique task/reference")
    t,r=tasks[0],keys[0]
    require(c["task_sha256"]==r["task_sha256"]==digest(canonical(t)) and
            t["split"]==candidate["split"],"task identity")
    raw,result=candidate_source(t,r,c["answer"])
    result.update(original_target_in_visible_context=r["original_target_in_visible_context"],
        checkpoint_sha256=candidate["checkpoint_sha256"],split=t["split"],
        dropped_prefix_tokens=c["dropped_prefix_tokens"],
        generated_unknown_tokens=c["generated_unknown_tokens"],
        proof_policy_verified=False,independent_kernel_verification=False,
        candidate_executed=False,release_admitted=False)
    return raw,result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prompts","reference","completion","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("prompts","reference","completion"):
        p.add_argument("--"+k+"-sha256",required=True)
    a=p.parse_args()
    raw=[]
    for k in ("prompts","reference","completion"):
        data=getattr(a,k).read_bytes()
        require(digest(data)==getattr(a,k+"_sha256"),"input identity")
        raw.append(strict_json(data))
    source,receipt=score(*raw)
    a.output.mkdir(mode=0o700)
    exclusive(a.output/"candidate-source.txt",source)
    exclusive(a.output/"receipt.json",(json.dumps(receipt,sort_keys=True,allow_nan=False)+"\n").encode())
if __name__=="__main__":main()
