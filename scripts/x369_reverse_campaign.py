"""Bounded native reverse CNS campaign, no live LILA during learning/eval.
Self-contained compact checkpoints; no original source graph or donor
keys opened on evaluation. One immutable update per invocation.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from torch import nn
from scripts.x369_plato_local import pinned,digest,atomic_save
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_run_connectome_maze import open_compact_core
from scripts.x369_capture_reverse_keys import read_bank,tensors
from scripts.x369_calibrate_fly_teacher import load_words,replay
from scripts.x369_teacher_geometry import fit_charts,Chart
from scripts.x369_adaptive_forward import adaptive_step
from models.x369_reduced_connectome import ReducedConnectome
from models.x369_fly_student import FlyTeacher
from models.x369_cns_symbol_recipient import CnsSymbolRecipient,reverse_objective,body_retention_loss,generate

SCHEMA="x369.reverse.checkpoint.v1"

def open_keys(s,base,bank):
    entries={r["id"]:r for r in bank if r["split"]=="train"};keys={}
    for spec in s["keys"]:
        q=torch.load(pinned(base,spec),map_location="cpu",weights_only=True,mmap=True)
        if (q["schema"]!="x369.reverse-keys.v1" or q["manifest_sha"]!=s["capture_manifest_sha"]
                or q["source"]!=s["lila"] or q["bank_sha"]!=s["bank"]["sha256"]
                or q["vocabulary_sha"]!=s["vocabulary"]["sha256"]):raise ValueError("causal key authority")
        for row in q["rows"]:
            i=row["id"];w=entries[i]["prefix"]+entries[i]["answer"] if i in entries else []
            v=row["keys"]
            if (i not in entries or i in keys or row["word"]!=w[:-1] or v.ndim!=2
                    or v.shape[0]!=len(w)-1 or v.shape[1]<1 or not v.is_floating_point()
                    or not torch.isfinite(v).all()):raise ValueError("exact train key coverage")
            keys[i]=v
    if set(keys)!=set(entries):raise ValueError("incomplete train key bank")
    if len({v.shape[1] for v in keys.values()})!=1:raise ValueError("mixed key widths")
    return keys

def architecture(model):
    core=model.core
    return dict(rank=core.n,alpha=core.alpha,source_identity=core.source_identity,
        layouts={k:"dictionary" if hasattr(getattr(core,k),"group") else "literal" for k in ("M","C")},
        vocab_size=model.vocab_size,body_dim=None if model.body_input is None else model.body_input.in_features,
        train_core=any(p.requires_grad for p in core.parameters()))

def restore(cp,device):
    # Reconstruct from checkpoint's actual current tile and buffer words.
    # Dummy site ports are replaced by strict load of saved wave buffers.
    a=cp["architecture"];state=cp["model"];rank=a["rank"]
    def layer(k):
        prefix="core."+k+"."
        p=dict(rank=rank,values=state[prefix+"values"].to(device))
        if a["layouts"][k]=="dictionary":
            p.update(layout="exact_dictionary_v1",**{n:state[prefix+n].to(device) for n in ("src","group","dst","gen")})
        elif a["layouts"][k]=="literal":p["ids"]=state[prefix+"ids"].to(device)
        else:raise ValueError("checkpoint carrier")
        return p
    m,c=layer("M"),layer("C");ref=m["values"]
    def zeros(k):return ref.new_zeros(state["core."+k].shape)
    extra={k:zeros(k) for k in ("D","P") if "core."+k in state}
    core=ReducedConnectome(m,c,zeros("B"),zeros("ports"),zeros("H"),
        alpha=a["alpha"],source_identity=a["source_identity"],**extra)
    model=CnsSymbolRecipient(core,a["vocab_size"],train_core=a["train_core"])
    if a["body_dim"] is not None:
        model.body_input=nn.Linear(a["body_dim"],core.B.shape[1]).to(ref).requires_grad_(False)
        model.body_output=nn.Linear(core.H.shape[0]+core.ports.shape[0],2).to(ref).requires_grad_(False)
    model.load_state_dict(state,strict=True)
    if any(not torch.isfinite(v).all() for v in model.parameters()):raise ValueError("nonfinite checkpoint")
    return model.eval()

@torch.no_grad()
def fit(model,bank,keys,s):
    by={r["id"]:r for r in bank if r["split"]=="train"};ids=s["fit_ids"]
    if not ids or len(set(ids))!=len(ids) or any(i not in by for i in ids):
        raise ValueError("registered train fit anchors")
    count=sum(len(by[i]["answer"]) for i in ids)
    if not 2<=count<=s["max_fit_anchors"]<=4096:raise ValueError("bounded fit anchors")
    cs=[];ls=[];ref=model.core.B
    for i in ids:
        x,y=tensors(by[i],ref.device);_,h,_=model(x);mask=y!=-100
        cs.append(h[mask]);ls.append(keys[i].to(ref)[mask[0]])
    c,l=torch.cat(cs).double(),torch.cat(ls).double();rank=s["rank"]
    for x in (c,l):
        v=torch.linalg.svdvals(x-x.mean(0))
        if type(rank)is not int or not 1<=rank<=v.numel() or not bool(v[rank-1]>v[0]*1e-10):
            raise ValueError("uninhabited common rank")
    tc,cc=fit_charts(l,c,rank)
    return dict(teacher=dict(mean=tc.mean.to(ref).cpu(),basis=tc.basis.to(ref).cpu()),
                cns=dict(mean=cc.mean.to(ref).cpu(),basis=cc.basis.to(ref).cpu()),anchors=count)

def teacher_word(row,bank,keys,mode,ref):
    v=keys[row["id"]].to(ref)
    if mode=="matched":return v[None]
    # Shift across words with the SAME answer length; single-answer
    # tasks still have a nontrivial negative control if keys differ.
    cohort=[r for r in bank if r["split"]=="train" and len(r["answer"])==len(row["answer"])]
    j=next(i for i,r in enumerate(cohort) if r["id"]==row["id"])
    if len(cohort)<2:raise ValueError("shuffled cohort absent")
    other=keys[cohort[(j+1)%len(cohort)]["id"]].to(ref)
    n=len(row["answer"]);out=v.clone();out[-n:]=other[-n:]
    if torch.equal(out[-n:],v[-n:]):raise ValueError("null shuffled key control")
    return out[None]

@torch.no_grad()
def evaluate(model,row):
    ref=model.core.B;x,y=tensors(row,ref.device);logits,_,_=model(x);mask=y!=-100
    ce=torch.nn.functional.cross_entropy(logits[mask],y[mask])
    prefix=ref.new_tensor([row["prefix"]],dtype=torch.long)
    pred=generate(model,prefix,len(row["answer"]))[0].cpu().tolist()
    return dict(id=row["id"],family=row["family"],domain=row["domain"],split=row["split"],
        answer=row["answer"],prediction=pred,exact=pred==row["answer"],
        teacher_forced_ce=float(ce),target_tokens=int(mask.sum()),live_donor=False)

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=("init","train","evaluate","body-replay"))
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--previous",type=Path);p.add_argument("--previous-sha")
    p.add_argument("--index",type=int);p.add_argument("--split",choices=("dev","heldout"),default="dev")
    p.add_argument("--soft-seconds",type=float,default=75.)
    a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=90:raise ValueError("manifest and budget")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if (s["schema"]!="x369.reverse-campaign.v1" or type(s["train_core"])is not bool
            or s["learning"] not in ("adamw","forward") or s["key_mode"] not in ("matched","shuffled","none")
            or type(s["seed"])is not int or not math.isfinite(s["lr"]) or s["lr"]<=0):
        raise ValueError("registered reverse arm")
    scope=s.get("train_core_scope","all" if s["train_core"] else "frozen")
    if scope not in ("all","sampled_C_only","frozen") or (scope!="frozen")!=s["train_core"]:
        raise ValueError("registered compact learning scope")
    weights={k:float(s[k]) for k in ("geometry_weight","relation_weight","body_weight")}
    if any(not 0<=v<float("inf") for v in weights.values()):raise ValueError("objective weights")
    assisted=bool(weights["geometry_weight"] or weights["relation_weight"])
    if assisted!=(s["key_mode"]!="none"):raise ValueError("explicit key ablation")
    if (a.previous is None)!=(a.previous_sha is None) or (a.action=="init")!=(a.previous is None):
        raise ValueError("checkpoint chain")
    vocab=json.loads(pinned(base,s["vocabulary"]).read_bytes());n=len(vocab["lila_token_ids"])
    bank=read_bank(pinned(base,s["bank"]),n,s["max_symbols"]);schedule=s["schedule"]
    if not schedule or any(type(i)is not int or not 0<=i<len(bank) or bank[i]["split"]!="train" for i in schedule):
        raise ValueError("registered training schedule")
    assert_gpu();torch.manual_seed(s["seed"]);device=torch.device("cuda:0")
    rev=0;charts=None;body_revision=None;prev=None
    if a.action=="init":
        if s["compact"].get("require_port_anchor") is not True:raise ValueError("production compact chart")
        core=open_compact_core(s["compact"],base,device)
        if s.get("body_calibration"):
            cp=torch.load(pinned(base,s["body_calibration"]),map_location="cpu",weights_only=True)
            if (cp["schema"]!="x369.fly-calibration.checkpoint.v1" or cp["complete"] is not True
                    or cp["hot_sha"]!=s["compact"]["hot"]["sha256"]):raise ValueError("calibrated body port identity")
            teacher=FlyTeacher(core,cp["sensor_dim"]);teacher.load_state_dict(cp["teacher"],strict=True)
            model=CnsSymbolRecipient.from_body_teacher(teacher,n,train_core=s["train_core"])
            body_revision=s["body_calibration"]["sha256"];del teacher,cp
        else:model=CnsSymbolRecipient(core,n,train_core=s["train_core"])
        del core
        if weights["body_weight"] and body_revision is None:raise ValueError("retention requires body port")
        if weights["geometry_weight"]:charts=fit(model,bank,open_keys(s,base,bank),s)
    else:
        if digest(a.previous)!=a.previous_sha:raise ValueError("parent bytes")
        prev=torch.load(a.previous,map_location="cpu",weights_only=True)
        if (prev["schema"]!=SCHEMA or prev["manifest_sha"]!=a.manifest_sha
                or prev["bank_sha"]!=s["bank"]["sha256"] or prev["vocabulary_sha"]!=s["vocabulary"]["sha256"]
                or not 0<=prev["revision"]<=len(schedule)):raise ValueError("checkpoint identity")
        model=restore(prev,device);rev=prev["revision"];charts=prev["charts"];body_revision=prev["body_revision"]
    if scope=="sampled_C_only":
        model.core.M.requires_grad_(False)
        model.core.C.requires_grad_(True)
    model.eval()
    if a.action in ("evaluate","body-replay"):
        # No key shards, live LILA, original graph, hot source packet,
        # body calibration checkpoint or fitted chart opened here.
        if rev!=len(schedule) and not (rev==0 and a.split=="dev"):
            raise ValueError("frozen evaluation boundary")
        if a.action=="evaluate":
            if a.index is None or not 0<=a.index<len(bank) or bank[a.index]["split"]!=a.split:raise ValueError("eval cohort")
            result=evaluate(model,bank[a.index])
        else:
            words=load_words(base,s["body_eval_banks"][a.split])
            if any(w["split"]!=a.split for w in words):raise ValueError("separate evaluator-only prior body bank")
            if a.index is None or not 0<=a.index<len(words) or words[a.index]["split"]!=a.split:raise ValueError("body evaluation cohort")
            if any(r.get("teacher_revision")!=body_revision for r in words[a.index]["records"]):
                raise ValueError("prior body revision")
            result=replay(model,words[a.index]["records"],recipient=True)
        result.update(schema="x369.reverse.eval.v1",manifest_sha=a.manifest_sha,checkpoint_sha=a.previous_sha,
                      revision=rev,split=a.split,index=a.index,action=a.action)
        with a.output.open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
        print(json.dumps(result,allow_nan=False),flush=True);return
    opt=None
    if s["learning"]=="adamw":
        opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=s["lr"])
        if prev is not None:opt.load_state_dict(prev["optimizer"])
    del prev
    result=dict(initialized=True)
    if a.action=="train":
        if rev>=len(schedule):raise ValueError("schedule complete")
        row=bank[schedule[rev]];ref=model.core.B;x,y=tensors(row,device)
        keys=teacher_word(row,bank,open_keys(s,base,bank),s["key_mode"],ref) if assisted else None
        c=Chart(**{k:v.to(ref) for k,v in charts["cns"].items()}) if charts else None
        t=Chart(**{k:v.to(ref) for k,v in charts["teacher"].items()}) if charts else None
        body=None
        if weights["body_weight"]:
            words=[r for r in load_words(base,s["retention_bank"]) if r["split"]=="train"]
            if not words:raise ValueError("retention train words")
            body=words[rev%len(words)]["records"]
        def objective():
            if time.monotonic()-start>=a.soft_seconds:raise TimeoutError("cooperative update deadline")
            loss,terms=reverse_objective(model,x,y,teacher_keys=keys,teacher_chart=t,cns_chart=c,
                geometry_weight=weights["geometry_weight"],relation_weight=weights["relation_weight"],
                core_identity=model.core.source_identity)
            if body is not None:
                retention=body_retention_loss(model,body,retention_revision=body_revision)
                loss=loss+weights["body_weight"]*retention;terms["body_retention"]=retention.detach()
            if not torch.isfinite(loss):raise ValueError("nonfinite joint objective")
            return loss,terms["symbol_ce"],int((y!=-100).sum()),{k:float(v) for k,v in terms.items()}
        try:
            torch.cuda.reset_peak_memory_stats(device)
            if opt is not None:
                opt.zero_grad(set_to_none=True);loss,ce,nt,terms=objective();loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                if time.monotonic()-start>=a.soft_seconds:raise TimeoutError("before update")
                opt.step();result=dict(objective=float(loss.detach()),terms=terms,target_tokens=nt,backward_calls=1)
            else:result=adaptive_step(model,None,rev,s["sigma"],objective=objective)
            torch.cuda.synchronize(device)
        except TimeoutError:
            print(json.dumps(dict(stage="deadline",revision=rev,parent_sha=a.previous_sha)),flush=True);return
        result.update(index=schedule[rev],peak_allocated=torch.cuda.max_memory_allocated(device),
                      peak_reserved=torch.cuda.max_memory_reserved(device));rev+=1
    atomic_save(a.output,dict(schema=SCHEMA,manifest_sha=a.manifest_sha,parent_sha=a.previous_sha,
        bank_sha=s["bank"]["sha256"],vocabulary_sha=s["vocabulary"]["sha256"],revision=rev,
        architecture=architecture(model),train_core_scope=scope,body_revision=body_revision,charts=charts,
        model=model.state_dict(),optimizer=None if opt is None else opt.state_dict(),result=result,
        source_calibration_scope="initialization_only",current_source_fidelity_certified=False))
    print(json.dumps(dict(revision=rev,seconds=time.monotonic()-start,output_sha=digest(a.output)),allow_nan=False),flush=True)
if __name__=="__main__":main()
