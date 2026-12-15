"""Native greedy ordinary text generation from the trained dense checkpoint."""
import argparse,json,time
from pathlib import Path
import torch
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.lila_dense_training_parity import load_dense_teacher
from scripts.train_lila_dense_gpu_smoke import assert_gpu
@torch.no_grad()
def generate(model,tok,prompt,budget,device):
    if not 0<budget<model.cfg.block_size:raise ValueError("token budget")
    ids=list(tok.encode(prompt)) or [tok.bos_id()]
    if any(not 0<=v<model.cfg.vocab_size for v in ids):raise ValueError("token ID")
    keep=model.cfg.block_size-budget;context=ids[-keep:];out=[]
    model.eval();stop="budget"
    for _ in range(budget):
        x=torch.tensor([context+out],dtype=torch.long,device=device)
        y=model(x)[0][0,-1]
        if not bool(torch.isfinite(y).all()):raise ValueError("nonfinite logits")
        v=int(y.argmax())
        if v==tok.eos_id():stop="eos";break
        out.append(v)
    return dict(text=tok.decode(out),ids=out,stop=stop,dropped_prompt_tokens=len(ids)-len(context))
def main():
    p=argparse.ArgumentParser()
    for k in ("checkpoint","tokenizer"):
        p.add_argument("--"+k,type=Path,required=True);p.add_argument("--"+k+"-sha256",required=True)
    p.add_argument("--prompt",required=True);p.add_argument("--max-tokens",type=int,default=32)
    a=p.parse_args()
    for k in ("checkpoint","tokenizer"):
        if file_sha256(getattr(a,k))!=getattr(a,k+"_sha256"):raise ValueError("input hash")
    import sentencepiece as spm
    assert_gpu();m=load_dense_teacher(a.checkpoint,None).to("cuda:0")
    t=spm.SentencePieceProcessor(model_file=str(a.tokenizer))
    if t.get_piece_size()!=m.cfg.vocab_size:raise ValueError("tokenizer vocab")
    torch.cuda.synchronize();start=time.perf_counter()
    r=generate(m,t,a.prompt,a.max_tokens,"cuda:0");torch.cuda.synchronize()
    r["seconds"]=time.perf_counter()-start;r["checkpoint_sha256"]=a.checkpoint_sha256
    print(json.dumps(r,ensure_ascii=False))
if __name__=="__main__":main()
