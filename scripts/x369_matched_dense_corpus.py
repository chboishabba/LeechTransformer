"""Matched dense corpus continuation: fresh/warm x geometry loss off/on.

Reuse the original LeechGPT and native smoke training/resume owner. This
changes lambda_geo only, NOT architecture or attention geometry. New
registration; no original F5 or heldout input.
Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
"""
import argparse,dataclasses,json,random
from pathlib import Path
import numpy as np
import torch
from models.model import LeechGPT
from scripts.lila_dense_training_parity import load_dense_teacher,validate_tokens
from scripts.train_lila_dense_gpu_smoke import (assert_gpu,train,settings,
    _restore_rng,_optimizer_state_compatible,SCHEMA)
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.x369_corpus_admission import require,strict_json
from scripts.run_x369_ordered_campaign import exclusive_json

ARMS=("fresh_off","fresh_on","warm_off","warm_on")
def initial(donor,arm,seed,weight):
    require(arm in ARMS and 0<weight<1,"arm/geometry weight")
    cfg=dataclasses.replace(donor.cfg,lambda_geo=weight if arm.endswith("_on") else 0.)
    torch.manual_seed(seed)
    model=LeechGPT(cfg)
    if arm.startswith("warm"):model.load_state_dict(donor.state_dict(),strict=True)
    else:
        # Fixed architecture buffers (Leech kernel, masks) stay identical
        # to the authenticated source in both initialisation families.
        with torch.no_grad():
            buffers=dict(model.named_buffers())
            for k,v in donor.named_buffers():buffers[k].copy_(v)
    return model

def run(a):
    require(min(a.steps,a.chunk_steps,a.batch)>0 and a.learning_rate>0 and a.grad_clip>0,"scope")
    gpu=assert_gpu();gpu["torch"]=str(gpu["torch"])
    require(str(gpu["architecture"]).startswith("gfx803"),"gfx803 identity")
    for p,h in ((a.teacher,a.teacher_sha256),(a.train_ids,a.train_ids_sha256)):
        require(file_sha256(p)==h,"input hash")
    require(bool(a.config)==bool(a.config_sha256) and
            (not a.config or file_sha256(a.config)==a.config_sha256),"config identity")
    root=Path(__file__).resolve().parents[1];source=source_identity(root,a.source_head)
    donor=load_dense_teacher(a.teacher,a.config)
    model=initial(donor,a.arm,a.seed,a.geometry_weight)
    initial_digest=model_digest(model)
    rows=np.load(a.train_ids,allow_pickle=False);validate_tokens(rows,model,a.batch)
    a.save_every=a.chunk_steps;a.output_dir=a.output
    a.run_settings=settings(a,a.teacher_sha256,a.train_ids_sha256,a.config_sha256)
    a.run_settings.update(kind="x369.matched-dense-corpus.v1",arm=a.arm,
        lambda_geo=model.cfg.lambda_geo,geometry_weight=a.geometry_weight,
        source=source,runtime=gpu,initial_model_sha256=initial_digest,
        parameter_count=sum(p.numel() for p in model.parameters()),
        optimizer_policy="reset_all_arms",heldout_selection=False)
    schedule=list(range(a.chunk_steps,a.steps,a.chunk_steps))+[a.steps]
    a.output.mkdir(parents=True,exist_ok=True);mp=a.output/"manifest.json"
    reg=dict(settings=a.run_settings,schedule=schedule)
    if mp.exists():require(strict_json(mp.read_bytes())==reg,"registration mismatch")
    else:exclusive_json(mp,reg)
    previous=None;start=0
    for ordinal,step in enumerate(schedule):
        rp=a.output/f"receipt_{step:06d}.json";cp=a.output/f"dense_step_{step:06d}.pt"
        if not rp.exists():
            require(not cp.exists(),"orphan checkpoint; inspect, never overwrite")
            break
        require(cp.exists(),"missing checkpoint")
        receipt=strict_json(rp.read_bytes())
        require(receipt["settings"]==a.run_settings and receipt["end_step"]==step
                and receipt["start_step"]==(schedule[ordinal-1] if ordinal else 0)
                and receipt["checkpoints_written"][-1]["sha256"]==file_sha256(cp),"receipt identity")
        start=step
    require(not any((a.output/f"receipt_{t:06d}.json").exists() or
                    (a.output/f"dense_step_{t:06d}.pt").exists() for t in schedule if t>start
                    and t!=next((k for k in schedule if k>start),None)),"noncontiguous checkpoint history")
    if start==a.steps:return {"status":"complete","step":start}
    del donor
    model.to("cuda:0");opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate)
    if start:
        previous=torch.load(a.output/f"dense_step_{start:06d}.pt",map_location="cpu",weights_only=True)
        require(previous["schema_version"]==SCHEMA and previous["step"]==start and
                previous["settings"]==a.run_settings and previous["config"]==dataclasses.asdict(model.cfg),
                "resume identity")
        model.load_state_dict(previous["model_state_dict"],strict=True)
        _optimizer_state_compatible(opt,previous["optimizer_state_dict"]);_restore_rng(previous["rng_state"])
    else:
        torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
        np.random.seed(a.seed);random.seed(a.seed)
    a.stop_after=next(t for t in schedule if t>start)
    result=train(model,rows,a,optimizer=opt,previous=previous,device="cuda:0",
        progress=lambda item: print(json.dumps(dict(step=item["step"],target=a.steps,
            ce=item["train_loss_nats"],tokens_per_second=item["train_tokens_per_second"],
            peak_bytes=item["gpu_peak_allocated_bytes"])),flush=True))
    require(source_identity(root,a.source_head)==source and
            file_sha256(a.train_ids)==a.train_ids_sha256 and file_sha256(a.teacher)==a.teacher_sha256
            and (not a.config or file_sha256(a.config)==a.config_sha256),"source changed")
    result.update(release_admitted=False,heldout_selection=False)
    exclusive_json(a.output/f"receipt_{a.stop_after:06d}.json",result)
    return dict(status="complete" if a.stop_after==a.steps else "in_progress",step=a.stop_after)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("teacher","config","train-ids","output"):
        p.add_argument("--"+k,type=Path,required=k!="config")
    for k in ("teacher","config","train-ids"):
        p.add_argument("--"+k+"-sha256",required=k!="config")
    p.add_argument("--source-head",required=True);p.add_argument("--arm",choices=ARMS,required=True)
    for k,v in (("steps",200),("chunk-steps",25),("batch",2),("seed",41)):
        p.add_argument("--"+k,type=int,default=v)
    for k,v in (("learning-rate",3e-4),("grad-clip",1.),("geometry-weight",.01)):
        p.add_argument("--"+k,type=float,default=v)
    print(json.dumps(run(p.parse_args())))
if __name__=="__main__":main()
