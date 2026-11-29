"""Same-architecture historical warm seed interventions with actual training.

Original Leech-LILA: Anatolii Kornienko; DASHI extension. Every arm resets
AdamW; only the six observed signed seed coordinates are changed in component
arms. Original recurrent/readout weights and unused seed columns are retained.
Separate experiment, not original source parity or F5 confirmation.
"""
from __future__ import annotations
import argparse, copy, json, random, time
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
from scripts.x369_translate_paired_checkpoint import restore, seed_weld
from scripts.x369_translation_repair import exact_seed_split
from scripts.x369_source_acceptance import source_identity, model_digest
from scripts.run_x369_phase_trajectory_gpu import snapshot, receipts, checkpoint_paths
from scripts.run_x369_fair_ordered_gpu import FairLearner
from models.geometric_fair_residual import fair_arm
from scripts.x369_ordered_checkpoint import trace_probe
from scripts.run_x369_ordered_campaign import exclusive_json, sha
from scripts.run_x369_geometry_training_gpu import groups, training_batch, metrics
from scripts.audit_x369_joint_action import select_contexts, task_digest
from scripts.train_x369_ordered_action import batch
from scripts.x369_corpus_admission import require

ARMS=("fresh","warm","equivariant","residual","equivariant_plus_null")
AFFINE_ARMS=("fresh","warm","equivariant","residual","relative_phase")
SCOPES=("seed","experts","transitions","readout","joint")

def inverse_seed(B, experts, width):
    """Exact branch-parity inverse on the historical six-coordinate image.
    Refuse an out-of-image proposal instead of silently projecting it.
    """
    import sympy as S
    B=S.Matrix(B)
    require(B.shape==(6,experts*2*width),"seed basis shape")
    m=S.zeros(3,experts*width); d=S.zeros(3,experts*width)
    for i in range(6):
        for e in range(experts):
            for j in range(width):
                a,b=B[i,e*2*width+j],B[i,e*2*width+width+j]
                if i<3:
                    require(S.simplify(a-b)==0,"mean branch parity")
                    m[i,e*width+j]=a
                else:
                    require(S.simplify(a+b)==0,"signed branch parity")
                    d[i-3,e*width+j]=a
    return m,d

def parameter_components(seed,experts,width,null_seed):
    """Use the prior exact Reynolds owner, with a null in the parameter image.

    Unlike arbitrary frozen history interventions, a trainable seed must
    obey mean/even and residual/odd branch parity before AND after projection.
    """
    import sympy as S
    B=S.Matrix(seed["historical_basis"])
    inverse_seed(B,experts,width)
    split=exact_seed_split(seed,experts,width)
    E=S.Matrix(split["equivariant_basis"]);R=S.Matrix(split["retained_residual"])
    inverse_seed(E,experts,width);inverse_seed(R,experts,width)
    rng=random.Random(null_seed);N=S.zeros(*B.shape)
    for i in range(6):
        for e in range(experts):
            for j in range(width):
                z=rng.randrange(-16,17)
                N[i,e*2*width+j]=z
                N[i,e*2*width+width+j]=z if i<3 else -z
    raw=exact_seed_split(dict(seed,historical_basis=[[str(x) for x in row]
                         for row in N.tolist()]),experts,width)
    N=S.Matrix(raw["retained_residual"])
    inverse_seed(N,experts,width)
    nr=sum(x*x for x in R);nn=sum(x*x for x in N)
    require(not nr or bool(nn),"zero parameter-image null")
    scale=S.sqrt(nr/nn) if nn else S.Integer(0)
    return split,{"equivariant":E,"residual":R,"equivariant_plus_null":E+scale*N}

@torch.no_grad()
def install_seed(model,B):
    m,d=inverse_seed(B,model.experts,model.width)
    def native(A,ref):
        return torch.tensor([[float(x) for x in row] for row in A.tolist()],
                            dtype=ref.dtype,device=ref.device).T.contiguous()
    mw=model.mean_seed.weight;dw=model.residual_seed.weight
    require(mw.shape==(model.experts*model.width,3) and
            dw.shape==(model.experts*model.width,6),"historical seed parameter contract")
    mw.copy_(native(m,mw));dw[:,:3].copy_(native(d,dw))
    # Exact mathematical branch inverse, then actual native basis check.
    got=seed_weld(model,SimpleNamespace(experts=model.experts,width=model.width))
    import sympy as S
    actual=S.Matrix(got["historical_basis"])
    delta=actual-S.Matrix(B)
    return dict(native_basis=got["historical_basis"],
                max_cast_defect=max(abs(float(x)) for x in delta),
                unused_signed_columns_retained=True)

def initialise(old,meta,arm,seed,mats,device,scope="seed"):
    torch.manual_seed(seed)
    if arm=="fresh":
        model=FairLearner(old.width,old.experts,True,"dense").to(device,torch.float32)
        # Keep the donor's geometric/null frame, independently randomize
        # the dense base and trainable initialization with the arm seed.
        model.history.source=fair_arm(model.history.source,meta["mode"],
                                     meta["null"],meta["ternary"],meta["seed"])
        model.history.source.history_cap=old.history.source.history_cap
        return model,{"kind":"fresh"}
    model=copy.deepcopy(old)
    if arm=="warm":return model,{"kind":"full_donor"}
    if scope!="seed":
        from scripts.x369_affine_phase_components import install_trainable
        return model,dict(kind=arm,scope=scope,components=install_trainable(model,scope,arm))
    return model,dict(kind=arm,**install_seed(model,mats[arm]))

def run(a):
    require(a.scope in SCOPES and a.arm in (ARMS if a.scope=="seed" else AFFINE_ARMS) and min(a.steps,a.chunk_steps,a.batch_size,a.contexts)>0,
            "campaign scope")
    require(torch.cuda.is_available() and bool(torch.version.hip) and
            torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx803"),
            "native gfx803 required")
    require(sha(a.phase_receipt)==a.phase_receipt_sha256,"phase receipt identity")
    dev=torch.device("cuda",0);root=Path(__file__).resolve().parents[1]
    src=source_identity(root,a.source_head)
    old,meta,rows,_=restore(a,root,dev);before=model_digest(old)
    mats={}
    if a.scope=="seed":
        basis=seed_weld(old,SimpleNamespace(experts=old.experts,width=old.width))
        _,mats=parameter_components(basis,old.experts,old.width,a.null_seed)
        for k in ("equivariant","residual","equivariant_plus_null"):
            inverse_seed(mats[k],old.experts,old.width)
    schedule=sorted({0,a.steps,*range(a.chunk_steps,a.steps,a.chunk_steps)})
    identity=dict(kind="x369_historical_seed_training.v1",source=src,
        donor_sha256=a.sha256,phase_manifest_sha256=a.phase_manifest_sha256,
        phase_receipt_sha256=a.phase_receipt_sha256,task_sha256=task_digest(rows),
        arm=a.arm,scope=a.scope,seed=a.seed,null_seed=a.null_seed,schedule=schedule,
        batch_size=a.batch_size,contexts=a.contexts,lr=.001,weight_decay=.1,
        optimizer_policy="reset_all_arms",frame_policy="same_donor_frame",null_policy="parameter_image_complement" if a.scope=="seed" else "relative_input_phase",runtime=dict(torch=str(torch.__version__),
        hip=torch.version.hip,arch=torch.cuda.get_device_properties(0).gcnArchName),
        release_admitted=False)
    d=a.output;d.mkdir(parents=True,exist_ok=True)
    mp=d/"manifest.json"
    if mp.exists():require(json.loads(mp.read_text())==identity,"registration mismatch")
    else:exclusive_json(mp,identity)
    found=receipts(d,schedule,identity)
    model,init=initialise(old,meta,a.arm,a.seed,mats,dev,a.scope)
    require(tuple((k,tuple(v.shape)) for k,v in model.named_parameters())==
            tuple((k,tuple(v.shape)) for k,v in old.named_parameters()),"architecture mismatch")
    donor_frames={k:v for k,v in old.named_buffers() if k.endswith(".frame")}
    arm_frames={k:v for k,v in model.named_buffers() if k.endswith(".frame")}
    require(donor_frames.keys()==arm_frames.keys() and all(torch.equal(v,arm_frames[k]) for k,v in donor_frames.items()),"frame mismatch")
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1)
    rng=random.Random(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed(a.seed)
    tr=[r for r in rows if r["split"]=="train"];train=groups(tr)
    sample=select_contexts(rows,a.contexts)
    start=0;elapsed=0.;peak=0
    def save(t):
        model.eval();p,r=checkpoint_paths(d,t);pr=trace_probe(model.eval(),tr,dev,torch.float32)
        train_score=metrics(model,[x for x in sample if x["split"]=="train"],dev)
        comp_score=metrics(model,[x for x in sample if x["split"]=="composition"],dev)
        payload=dict(kind=identity["kind"],identity=identity,step=t,probe=pr,
            model=model.state_dict(),optimizer=opt.state_dict(),
            python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),
            device_rng=torch.cuda.get_rng_state(dev),train_seconds=elapsed,
            peak_allocated_bytes=peak,initialisation=init)
        result=dict(identity=identity,step=t,sha256=snapshot(p,payload),probe=pr,
            train_seconds=elapsed,peak_allocated_bytes=peak,
            train=train_score,composition=comp_score,
            initialisation=init,heldout_selected=False,release_admitted=False)
        exclusive_json(r,result);return result
    if found:
        r=found[-1];start=r["step"];p,_=checkpoint_paths(d,start)
        require(sha(p)==r["sha256"],"checkpoint digest")
        q=torch.load(p,map_location="cpu",weights_only=True)
        require(q["identity"]==identity and q["kind"]==identity["kind"] and
                q["step"]==start and q["probe"]==r["probe"],"checkpoint identity")
        model.load_state_dict(q["model"],strict=True);opt.load_state_dict(q["optimizer"])
        require(all(torch.equal(v,dict(model.named_buffers())[k]) for k,v in donor_frames.items()),"resumed frame mismatch")
        require(trace_probe(model.eval(),tr,dev,torch.float32)==r["probe"],"resume trace mismatch")
        rng.setstate(q["python_rng"]);torch.set_rng_state(q["torch_rng"])
        torch.cuda.set_rng_state(q["device_rng"],dev)
        elapsed=q["train_seconds"];peak=q["peak_allocated_bytes"];init=q["initialisation"]
        del q
    else:save(0)
    if start==a.steps:return found[-1]
    stop=next(t for t in schedule if t>start)
    torch.cuda.synchronize(dev);torch.cuda.reset_peak_memory_stats(dev);clock=time.perf_counter()
    for t in range(start+1,stop+1):
        model.train();rs=training_batch(train,rng,a.batch_size)
        s,o,y=batch(rs,"signed",dev,torch.float32);opt.zero_grad(set_to_none=True)
        pred=model(s,o);loss=sum(F.cross_entropy(v,y[:,i]) for i,v in enumerate(pred))
        require(bool(torch.isfinite(loss)),"nonfinite training loss")
        loss.backward()
        require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                "nonfinite gradient")
        opt.step()
    torch.cuda.synchronize(dev);elapsed+=time.perf_counter()-clock
    peak=max(peak,torch.cuda.max_memory_allocated(dev))
    require(model_digest(old)==before and source_identity(root,a.source_head)==src,"donor/source mutated")
    return save(stop)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","phase-manifest","phase-receipt","output"):
        p.add_argument("--"+k,type=Path,required=True)
    for k in ("sha256","source-head","phase-manifest-sha256","phase-receipt-sha256"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--arm",choices=sorted(set(ARMS+AFFINE_ARMS)),required=True)
    p.add_argument("--scope",choices=SCOPES,default="seed")
    for k,v in (("seed",41),("null-seed",719),("steps",2000),("chunk-steps",100),
                ("batch-size",128),("contexts",2)):
        p.add_argument("--"+k,type=int,default=v)
    a=p.parse_args();r=run(a)
    print(json.dumps(dict(arm=a.arm,seed=a.seed,step=r["step"],sha256=r["sha256"],
                          release_admitted=False)),flush=True)
if __name__=="__main__":main()
