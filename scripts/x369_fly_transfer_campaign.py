"""Offline native LILA body-transfer campaign on attributed causal episodes.
Uses the actual FlyStudent and existing adaptive learner. Physical
rollout acquisition is a separate port; fixed-word replay is not a
successful navigation experiment. Donor keys and actions are train-only.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save,open_source
from scripts.x369_p0_active import initialise,mode_contract
from scripts.x369_calibrate_fly_teacher import load_words
from scripts.x369_teacher_geometry import fit_charts,Chart
from scripts.x369_fly_geometry_capture import body_geometry_objective
from scripts.x369_adaptive_forward import adaptive_step
from models.x369_fly_student import FlyStudent,transfer_objective

SCHEMA="x369.fly-transfer.checkpoint.v1"
ARMS=("task_only","task_ooda","teacher_action","teacher_ooda","shuffled_teacher","shuffled_ooda")

def open_student(s,base):
    torch.manual_seed(s["seed"])
    model,_,_,encode,_,_,_=open_source(s["lila"],base)
    model,_=initialise(model,dict(initialization="warm",seed=s["seed"],lambda_geo=model.cfg.lambda_geo,
        mode=s["lila"]["mode"],train_scope=s.get("backbone_scope","all_active")))
    if s.get("backbone_scope")=="frozen":model.requires_grad_(False)
    tokens=encode(s["task_prefix"])
    return FlyStudent(model,tokens,s["sensor_dim"],s["memory_dim"],
        mode_kwargs=mode_contract(model,s["lila"]["mode"])["forward_kwargs"]).eval()

def read_keys(base,s,bank):
    keys={};train={e["id"]:e for e in bank if e["split"]=="train"}
    kind=s.get("geometry_signal_kind","continuous_model")
    revision=s.get("geometry_revision",s.get("teacher_revision"))
    if kind not in ("continuous_model","simulated_spikes","recorded_spikes") or not revision:
        raise ValueError("explicit geometry signal authority")
    for spec in s["geometry_keys"]:
        v=torch.load(pinned(base,spec),map_location="cpu",weights_only=True,mmap=True)
        if v["bank_sha"]!=s["bank"]["sha256"]:raise ValueError("body key bank identity")
        if v["schema"]=="x369.fly-geometry-keys.v1":
            if kind!="continuous_model" or v["teacher_revision"]!=revision:
                raise ValueError("legacy continuous teacher identity")
        elif v["schema"]=="x369.fly-timed-geometry-keys.v1":
            if (v["signal_kind"]!=kind or v["cns_revision"]!=revision
                    or v["clock_revision"]!=s["geometry_clock_revision"]
                    or v["port_revision"]!=s["geometry_port_revision"]
                    or v["lag_decisions"]!=0):
                raise ValueError("timed geometry authority")
        else:raise ValueError("geometry schema")
        for r in v["rows"]:
            i=r["id"];x=r["keys"]
            if (i not in train or i in keys or x.ndim!=2 or x.shape[0]!=len(train[i]["records"])
                    or x.shape[1]<1 or not torch.isfinite(x).all()):raise ValueError("body key coverage")
            keys[i]=x
    if set(keys)!=set(train):raise ValueError("incomplete train body keys")
    return keys

@torch.no_grad()
def fit(model,bank,keys,s):
    ids=s["fit_ids"];rows={r["id"]:r for r in bank if r["split"]=="train"}
    if not ids or len(set(ids))!=len(ids) or any(i not in rows for i in ids):raise ValueError("train fit IDs")
    count=sum(len(rows[i]["records"]) for i in ids)
    if not 2<=count<=s["max_fit_anchors"]<=4096:raise ValueError("bounded fit")
    h=[];t=[];ref=model.sensory.weight
    for i in ids:
        z=model.reset()
        for r in rows[i]["records"]:
            z,_=model.step(ref.new_tensor(r["observation"])[None,:],z);h.append(z)
        t.append(keys[i].to(ref))
    h,t=torch.cat(h).double(),torch.cat(t).double()
    for x in (h,t):
        v=torch.linalg.svdvals(x-x.mean(0));rank=s["rank"]
        if type(rank)is not int or not 1<=rank<=v.numel() or not bool(v[rank-1]>v[0]*1e-10):
            raise ValueError("uninhabited fit rank")
    tc,sc=fit_charts(t,h,s["rank"])
    return dict(teacher=dict(mean=tc.mean.to(ref).cpu(),basis=tc.basis.to(ref).cpu()),
                student=dict(mean=sc.mean.to(ref).cpu(),basis=sc.basis.to(ref).cpu()))

@torch.no_grad()
def evaluate(model,word):
    ref=model.sensory.weight;z=model.reset();errors=[];pred=[]
    for r in word:
        z,a=model.step(ref.new_tensor(r["observation"])[None,:],z)
        # Compare to recorded actual commands, never pass them into policy.
        y=ref.new_tensor(r["command"])[None,:]
        errors.append(float((a-y).abs().mean()));pred.append(a[0].cpu().tolist())
    return dict(command_mae=sum(errors)/len(errors),commands=pred,steps=len(errors),
        live_teacher=False,physical_rollout=False)


def warm_student(model,s,base,bank):
    """Start a new immutable data round from the previous completed student.
    Reset optimizer and refit geometry on current train bank. Never carry
    fitted charts or prior donor labels as though they belonged to this round.
    """
    if (s.get("warm_student") is None)!=(s.get("warm_manifest") is None):
        raise ValueError("warm-start identity pair")
    if s.get("warm_student") is None:return None
    p=pinned(base,s["warm_manifest"]);old=json.loads(p.read_bytes())
    fields=("lila","task_prefix","sensor_dim","memory_dim","sensor_names","sensor_scale",
            "physical_chart_sha","backbone_scope")
    if old["schema"]!="x369.fly-transfer.v1" or any(old.get(k)!=s.get(k) for k in fields):
        raise ValueError("same native learner/physical chart")
    families={};layouts={}
    def admit(words):
        for e in words:
            if families.setdefault(e["family"],e["split"])!=e["split"]:
                raise ValueError("warm round family leakage")
            if e.get("layout") and layouts.setdefault(e["layout"],e["split"])!=e["split"]:
                raise ValueError("warm round layout leakage")
    admit(bank);ancestor=old;ap=p;seen=set()
    while True:
        h=digest(ap)
        if h in seen or len(seen)>=128:raise ValueError("bounded acyclic warm lineage")
        seen.add(h);admit(load_words(ap.parent,ancestor["bank"]))
        if not ancestor.get("warm_manifest"):break
        ap=pinned(ap.parent,ancestor["warm_manifest"]);ancestor=json.loads(ap.read_bytes())
        if ancestor["schema"]!="x369.fly-transfer.v1" or any(ancestor.get(k)!=s.get(k) for k in fields):
            raise ValueError("same ancestral native learner")
    cp=torch.load(pinned(base,s["warm_student"]),map_location="cpu",weights_only=True,mmap=True)
    if (cp["schema"]!=SCHEMA or cp["manifest_sha"]!=s["warm_manifest"]["sha256"]
            or cp["revision"]!=len(old["schedule"])):
        raise ValueError("completed prior student revision")
    model.load_state_dict(cp["model"],strict=True)
    return s["warm_student"]["sha256"]

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=("init","train","evaluate"))
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--previous",type=Path);p.add_argument("--previous-sha")
    p.add_argument("--index",type=int);p.add_argument("--soft-seconds",type=float,default=75.)
    a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha or not 0<a.soft_seconds<=90:raise ValueError("manifest/budget")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if (s["schema"]!="x369.fly-transfer.v1" or s["arm"] not in ARMS or s["learning"] not in ("adamw","forward")
            or s["lila"]["kind"]!="lila" or s.get("backbone_scope","all_active") not in ("all_active","moe_only","frozen")
            or not math.isfinite(s["lr"]) or s["lr"]<=0):raise ValueError("native fly arm")
    weights={k:float(s[k]) for k in ("teacher_weight","process_weight","geometry_weight","relation_weight")}
    if any(not 0<=v<float("inf") for v in weights.values()):raise ValueError("objective weights")
    if (a.previous is None)!=(a.previous_sha is None) or (a.action=="init")!=(a.previous is None):
        raise ValueError("checkpoint chain")
    bank=load_words(base,s["bank"]);schedule=s["schedule"]
    if not schedule or any(type(i)is not int or not 0<=i<len(bank) or bank[i]["split"]!="train" for i in schedule):
        raise ValueError("registered train schedule")
    geometry=bool(weights["geometry_weight"] or weights["relation_weight"])
    if s.get("geometry_mode","matched") not in ("matched","shuffled"):raise ValueError("geometry ablation")
    assisted=s["arm"] not in ("task_only","task_ooda")
    if assisted and not s.get("teacher_revision"):raise ValueError("action teacher authority")
    if geometry and not s.get("geometry_revision",s.get("teacher_revision")):raise ValueError("geometry authority")
    model=open_student(s,base);ref=model.sensory.weight;rev=0;charts=None;prev=None;warm_sha=None
    if a.previous:
        if digest(a.previous)!=a.previous_sha:raise ValueError("parent bytes")
        prev=torch.load(a.previous,map_location="cpu",weights_only=True)
        if prev["schema"]!=SCHEMA or prev["manifest_sha"]!=a.manifest_sha or not 0<=prev["revision"]<=len(schedule):
            raise ValueError("checkpoint identity")
        model.load_state_dict(prev["model"],strict=True);rev=prev["revision"];charts=prev["charts"]
        warm_sha=prev.get("warm_sha")
        if warm_sha!=(None if not s.get("warm_student") else s["warm_student"]["sha256"]):
            raise ValueError("warm lineage")
    else:
        warm_sha=warm_student(model,s,base,bank)
        if geometry:charts=fit(model,bank,read_keys(base,s,bank),s)
    if a.action=="evaluate":
        if rev!=len(schedule) or a.index is None or not 0<=a.index<len(bank) or bank[a.index]["split"] not in ("dev","heldout"):
            raise ValueError("frozen evaluation")
        result=evaluate(model,bank[a.index]["records"])
        result.update(schema="x369.fly-transfer.replay.v1",manifest_sha=a.manifest_sha,checkpoint_sha=a.previous_sha,
                      split=bank[a.index]["split"],index=a.index)
        with a.output.open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
        return
    opt=None
    if s["learning"]=="adamw":
        opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=s["lr"])
        if prev is not None:opt.load_state_dict(prev["optimizer"])
    del prev
    result=dict(initialized=True)
    if a.action=="train":
        if rev>=len(schedule):raise ValueError("schedule complete")
        episode=bank[schedule[rev]];word=episode["records"]
        if assisted and any(r.get("teacher_revision")!=s["teacher_revision"] for r in word):
            raise ValueError("train teacher revision")
        keys=None;t=c=None
        if charts:
            all_keys=read_keys(base,s,bank);keys=all_keys[episode["id"]].to(ref)
            if s.get("geometry_mode","matched")=="shuffled":
                cohort=[e for e in bank if e["split"]=="train" and len(e["records"])==len(word)]
                i=next(i for i,e in enumerate(cohort) if e["id"]==episode["id"])
                if len(cohort)<2:raise ValueError("shuffled geometry cohort absent")
                alt=all_keys[cohort[(i+1)%len(cohort)]["id"]].to(ref)
                if torch.equal(alt,keys):raise ValueError("null geometry shuffle")
                keys=alt
            t=Chart(**{k:v.to(ref) for k,v in charts["teacher"].items()})
            c=Chart(**{k:v.to(ref) for k,v in charts["student"].items()})
        def objective():
            if time.monotonic()-start>=a.soft_seconds:raise TimeoutError("episode deadline")
            base_loss=transfer_objective(model,word,arm=s["arm"],teacher_weight=weights["teacher_weight"],
                process_weight=weights["process_weight"])
            loss=base_loss;terms=dict(body=float(base_loss.detach()))
            if keys is not None:
                g=body_geometry_objective(model,word,keys,t,c,chart_weight=weights["geometry_weight"],relation_weight=weights["relation_weight"])
                loss=loss+g;terms["geometry"]=float(g.detach())
            if not torch.isfinite(loss):raise ValueError("finite joint objective")
            return loss,base_loss,len(word),terms
        try:
            torch.cuda.reset_peak_memory_stats(ref.device)
            if opt is None:result=adaptive_step(model,None,rev,s["sigma"],objective=objective)
            else:
                opt.zero_grad(set_to_none=True);loss,_,_,terms=objective();loss.backward()
                torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad],1.,error_if_nonfinite=True)
                if time.monotonic()-start>=a.soft_seconds:raise TimeoutError("before update")
                opt.step();result=dict(objective=float(loss.detach()),terms=terms,backward_calls=1)
            torch.cuda.synchronize(ref.device)
        except TimeoutError:
            print(json.dumps(dict(stage="deadline",revision=rev,parent_sha=a.previous_sha)),flush=True);return
        result.update(index=schedule[rev],peak_allocated=torch.cuda.max_memory_allocated(ref.device),
                      peak_reserved=torch.cuda.max_memory_reserved(ref.device));rev+=1
    atomic_save(a.output,dict(schema=SCHEMA,manifest_sha=a.manifest_sha,parent_sha=a.previous_sha,revision=rev,
        model=model.state_dict(),optimizer=None if opt is None else opt.state_dict(),charts=charts,
        result=result,warm_sha=warm_sha,optimizer_reset_at_round_init=True,live_teacher_in_student=False,physical_rollout_certified=False))
    print(json.dumps(dict(revision=rev,seconds=time.monotonic()-start,output_sha=digest(a.output)),allow_nan=False),flush=True)
if __name__=="__main__":main()
