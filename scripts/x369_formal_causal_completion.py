"""Native causal prefix completion on frozen formal tasks.

Original Leech-LILA: Anatolii Kornienko; DASHI extension.
No private reference file is read by the decoder. This is a causal
baseline, not a trained fill-in-middle model or proof acceptance.
"""
import argparse,json
from pathlib import Path
import torch
from scripts.x369_corpus_admission import digest,require,strict_json
from scripts.x369_formal_completion import canonical
from scripts.lila_dense_training_parity import load_dense_teacher
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_translate_paired_checkpoint import exclusive

@torch.no_grad()
def decode(model,tokenizer,task,device,max_tokens):
    require(type(max_tokens) is int and 0<max_tokens<model.cfg.block_size,"decode budget")
    raw=list(tokenizer.encode(task["prefix"]))
    if not raw:
        bos=tokenizer.bos_id()
        require(0<=bos<model.cfg.vocab_size,"empty prefix and no BOS")
        raw=[bos]
    require(all(type(t) is int and 0<=t<model.cfg.vocab_size for t in raw),"prefix tokens")
    keep=model.cfg.block_size-max_tokens
    ids=raw[-keep:];dropped=len(raw)-len(ids)
    context=torch.tensor([ids],device=device,dtype=torch.long)
    generated=[];stop="budget"
    model.eval()
    for _ in range(max_tokens):
        logits=model(context)[0][0,-1]
        require(bool(torch.isfinite(logits).all()),"nonfinite completion logits")
        t=int(logits.argmax())
        if t==tokenizer.eos_id():
            stop="eos";break
        generated.append(t)
        context=torch.cat((context,context.new_tensor([[t]])),dim=1)
    return dict(id=task["id"],task_sha256=digest(canonical(task)),
        answer=tokenizer.decode(generated),generated_ids=generated,
        prompt_ids_sha256=digest(canonical(ids)),prefix_tokens=len(raw),
        dropped_prefix_tokens=dropped,suffix_used=False,stop=stop,
        generated_unknown_tokens=sum(t==tokenizer.unk_id() for t in generated),
        kernel_acceptance=False)

def run(a):
    require(not a.output.exists(),"fresh output")
    for path,h in ((a.prompts,a.prompts_sha256),(a.checkpoint,a.checkpoint_sha256),
                    (a.tokenizer,a.tokenizer_sha256)):
        require(digest(path.read_bytes())==h,"input digest")
    require(bool(a.config)==bool(a.config_sha256) and
            (not a.config or digest(a.config.read_bytes())==a.config_sha256),"config digest")
    p=strict_json(a.prompts.read_bytes())
    require(p["schema"]=="x369.formal-completion-prompts.v1","prompt schema")
    tasks=[t for t in p["tasks"] if t["split"]==a.split]
    require(bool(tasks) and len({t["id"] for t in tasks})==len(tasks),"task selection")
    require(all(set(t)=={"id","family","split","mode","prefix","suffix"} and
                t["family"] in {"lean","agda"} for t in tasks),"public prompt fields")
    # Explicit task selection permits one bounded invocation per task;
    # selection by ID is fixed by operator, never by model score.
    tasks=[t for t in tasks if t["id"]==a.task_id]
    require(len(tasks)==1,"task ID not in chosen split")
    import sentencepiece as spm
    gpu=assert_gpu();dev="cuda:0"
    tokenizer=spm.SentencePieceProcessor(model_proto=a.tokenizer.read_bytes())
    model=load_dense_teacher(a.checkpoint,a.config).to(dev)
    require(tokenizer.get_piece_size()==model.cfg.vocab_size,"vocab mismatch")
    out=decode(model,tokenizer,tasks[0],dev,a.max_tokens)
    for path,h in ((a.prompts,a.prompts_sha256),(a.checkpoint,a.checkpoint_sha256),
                    (a.tokenizer,a.tokenizer_sha256)):
        require(digest(path.read_bytes())==h,"input changed")
    if a.config:require(digest(a.config.read_bytes())==a.config_sha256,"config changed")
    result=dict(schema="x369.formal-causal-completion.v1",gpu=gpu,
        prompts_sha256=a.prompts_sha256,checkpoint_sha256=a.checkpoint_sha256,
        tokenizer_sha256=a.tokenizer_sha256,config_sha256=a.config_sha256,
        split=a.split,max_tokens=a.max_tokens,mode="causal_prefix_greedy",
        private_reference_read=False,release_admitted=False,candidate=out)
    exclusive(a.output,(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n").encode())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prompts","checkpoint","tokenizer","config","output"):
        p.add_argument("--"+k,type=Path,required=k!="config")
    for k in ("prompts","checkpoint","tokenizer","config"):
        p.add_argument("--"+k+"-sha256",required=k!="config")
    p.add_argument("--split",choices=("development","heldout"),required=True)
    p.add_argument("--task-id",required=True)
    p.add_argument("--max-tokens",type=int,default=32)
    run(p.parse_args())
if __name__=="__main__":main()
