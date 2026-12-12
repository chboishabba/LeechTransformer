"""Bounded development evaluation of an existing, immutable P0 run.

Execute this utility from a NEW checkout while the actual learner remains
in the old pinned checkout. Each native child reopens the same trained
model/branch and evaluates a fixed contiguous slice of the ORIGINAL dev
array. No modification of old specs, optimizer state or evaluation files.
Original Leech-LILA: Anatolii Kornienko; DASHI extensions.
"""
import argparse,json,math,subprocess,sys,time
from pathlib import Path

def owners(checkout):
    sys.path.insert(0,str(checkout))
    from scripts.x369_source_acceptance import source_identity
    from scripts.x369_corpus_admission import require,strict_json
    from scripts.gfx803_moe_gpu_gate import file_sha256
    return source_identity,require,strict_json,file_sha256

def context(a):
    source_identity,require,read,sha=owners(a.checkout)
    s=read(a.spec.read_bytes())
    require(s["schema"]=="x369.p0-active.v1","active run only")
    reg=read((a.run/"p0-registration.json").read_bytes())
    require(reg["spec"]==s and source_identity(a.checkout,s["source_head"])==reg["settings"]["source"],
            "original source registration")
    p=(a.spec.parent/s["dev_ids"]["path"]).resolve(strict=True)
    require(sha(p)==s["dev_ids"]["sha256"],"original dev bytes")
    require(a.step==0 or a.step in reg["schedule"],"registered step")
    if a.step==0:
        cp=(a.spec.parent/s["teacher"]["path"]).resolve(strict=True)
        require(sha(cp)==s["teacher"]["sha256"],"initial donor identity")
        h=None
    else:
        cp=a.run/"training"/f"dense_step_{a.step:06d}.pt"
        q=read((a.run/"training"/f"receipt_{a.step:06d}.json").read_bytes())
        h=sha(cp)
        require(q["settings"]==reg["settings"] and q["end_step"]==a.step and
                q["checkpoints_written"][-1]["sha256"]==h and q["active_moe_updated"] is True,
                "checkpoint identity")
    identity=dict(schema="x369.p0-sharded-dev.v1",source_head=s["source_head"],
        registration_sha256=sha(a.run/"p0-registration.json"),checkpoint_sha256=h,
        step=a.step,initial_model_sha256=reg["settings"]["initial_model_sha256"],ids_sha256=s["dev_ids"]["sha256"],execution=reg["settings"]["execution"],
        runtime=reg["settings"]["runtime"],batch=s["batch"],shard_rows=a.shard_rows)
    return s,reg,p,cp,identity

def evaluate_slice(model,rows,lo,hi,batch,kwargs,device,guard=lambda:None):
    """Original fixed-window next-token evaluation; caller owns source pins."""
    import torch,math
    from torch.nn import functional as F
    if not (type(batch) is int and batch>0 and 0<=lo<hi<=len(rows)):
        raise ValueError("evaluation slice")
    loss=0.;n=0;correct=0
    with torch.no_grad():
        for i in range(lo,hi,batch):
            guard()
            x=torch.as_tensor(rows[i:min(i+batch,hi)].copy(),device=device,dtype=torch.long)
            y=model(x[:,:-1].contiguous(),**kwargs)[0];target=x[:,1:]
            if not bool(torch.isfinite(y).all()):raise ValueError("nonfinite logits")
            loss+=float(F.cross_entropy(y.flatten(0,1),target.flatten(),reduction="sum"))
            correct+=int((y.argmax(-1)==target).sum());n+=target.numel()
        guard()
    if not math.isfinite(loss):raise ValueError("nonfinite evaluation loss")
    return dict(loss_sum=loss,target_tokens=n,top1_correct=correct)


def worker(a):
    import numpy as np,torch
    from torch.nn import functional as F
    from scripts.x369_p0_active import load_model,mode_contract,initialise,admission
    from scripts.x369_source_acceptance import model_digest
    from scripts.train_lila_dense_gpu_smoke import assert_gpu
    from scripts.lila_dense_training_parity import validate_tokens
    from scripts.run_x369_ordered_campaign import exclusive_json
    source_identity,require,read,sha=owners(a.checkout)
    s,reg,p,cp,identity=context(a)
    rows=np.load(p,allow_pickle=False)
    if a.step==0:
        assets=admission(s,a.spec.parent)
        model,_=initialise(load_model(cp,assets.get("config")),s)
        require(model_digest(model)==identity["initial_model_sha256"],"initial model identity")
    else:model=load_model(cp)
    require(mode_contract(model,s["mode"])==identity["execution"],"same execution branch")
    gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
    require(gpu==identity["runtime"],"same native runtime")
    validate_tokens(rows,model,1)
    lo=a.start;hi=min(lo+a.shard_rows,len(rows))
    require(0<=lo<hi and lo%a.shard_rows==0 and a.shard_rows%s["batch"]==0,"shard boundary")
    model.to("cuda:0").eval()
    kwargs=identity["execution"]["forward_kwargs"]
    torch.cuda.synchronize();tic=time.perf_counter()
    counts=evaluate_slice(model,rows,lo,hi,s['batch'],kwargs,'cuda:0')
    torch.cuda.synchronize()
    require(source_identity(a.checkout,s["source_head"])==reg["settings"]["source"] and
            sha(cp)==(s["teacher"]["sha256"] if a.step==0 else identity["checkpoint_sha256"]) and sha(p)==identity["ids_sha256"],"source changed")
    exclusive_json(a.output/f"rows_{lo:06d}.json",dict(identity=identity,start=lo,end=hi,
        **counts,seconds=time.perf_counter()-tic))

def merge(receipts,identity,nrows,width):
    pos=0;total=0;correct=0;losses=[]
    for q in receipts:
        end=min(pos+identity["shard_rows"],nrows)
        if (q["identity"]!=identity or q["start"]!=pos or q["end"]!=end or
            q["target_tokens"]!=(end-pos)*(width-1) or not math.isfinite(q["loss_sum"]) or
            q["loss_sum"]<0 or not 0<=q["top1_correct"]<=q["target_tokens"]):
            raise ValueError("shard identity/coverage")
        total+=q["target_tokens"];correct+=q["top1_correct"];losses.append(q["loss_sum"]);pos=end
    if pos!=nrows or total<=0:raise ValueError("incomplete development coverage")
    ce=math.fsum(losses)/total
    return dict(identity=identity,rows=nrows,target_tokens=total,top1_correct=correct,
        ce_nats=ce,perplexity=math.exp(ce),full_development_coverage=True,
        layer_probes_included=False,original_receipt_replaced=False,release_admitted=False)

def run(a):
    source_identity,require,read,sha=owners(a.checkout)
    require(1<=a.shard_rows<=128 and 0<a.timeout<=90,"bounded evaluation")
    if a.start is not None:return worker(a)
    import numpy as np
    from scripts.x369_p0_active import read_chain
    from scripts.x369_p0_learner import run_lock
    from scripts.run_x369_ordered_campaign import exclusive_json
    with run_lock(a.run):
        s,reg,p,cp,identity=context(a)
        step,_=read_chain(a.run/"training",s,reg["settings"])
        require(a.step<=step,"uncommitted checkpoint")
        rows=np.load(p,allow_pickle=False)
        require(rows.ndim==2 and len(rows)>0 and rows.shape[1]>1 and a.shard_rows%s["batch"]==0,"development shape")
        a.output.mkdir(parents=True,exist_ok=True)
        mp=a.output/"manifest.json"
        if mp.exists():require(read(mp.read_bytes())==identity,"shard registration changed")
        else:
            require(not any(a.output.iterdir()),"unregistered output");exclusive_json(mp,identity)
        receipts=[]
        for lo in range(0,len(rows),a.shard_rows):
            rp=a.output/f"rows_{lo:06d}.json"
            if not rp.exists():
                cmd=[sys.executable,str(Path(__file__).resolve()),"--checkout",str(a.checkout),
                    "--spec",str(a.spec),"--run",str(a.run),"--step",str(a.step),
                    "--output",str(a.output),"--shard-rows",str(a.shard_rows),"--start",str(lo)]
                subprocess.run(cmd,cwd=a.checkout,timeout=a.timeout,check=True)
            q=read(rp.read_bytes())
            require(q["identity"]==identity and q["start"]==lo,"shard identity")
            receipts.append(q)
            print(json.dumps(dict(step=a.step,rows_done=q["end"],rows_total=len(rows))),flush=True)
        result=merge(receipts,identity,len(rows),rows.shape[1])
        out=a.output/"development.json"
        if out.exists():require(read(out.read_bytes())==result,"summary changed")
        else:exclusive_json(out,result)
        print(json.dumps(result,allow_nan=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkout","spec","run","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--step",type=int,required=True);p.add_argument("--shard-rows",type=int,default=4)
    p.add_argument("--timeout",type=float,default=90);p.add_argument("--start",type=int)
    a=p.parse_args()
    for k in ("checkout","spec","run","output"):setattr(a,k,getattr(a,k).resolve())
    run(a)
if __name__=="__main__":main()
