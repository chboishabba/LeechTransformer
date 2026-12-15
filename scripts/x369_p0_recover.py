"""Recover our historical DASHI language weights for P0, without training.

Original Leech-LILA: Anatolii Kornienko; DASHI extensions.
A repaired C2 full model or an explicitly selected fitted R4 residual
is a warm start. Arithmetic/ordered-action checkpoints are NOT GPT
weights. No original dense fallback or implicit best-model selection.
"""
import argparse,dataclasses,json
from pathlib import Path
import torch
from scripts.x369_p0_active import load_model,mode_contract,admission,validate_data
from scripts.x369_corpus_admission import require,strict_json
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.x369_source_acceptance import source_identity,model_digest
from scripts.train_lila_dense_gpu_smoke import to_cpu_tree,same_tree
from scripts.run_x369_ordered_campaign import exclusive_json
from models.x369_fair_c3_residual import restore_residual_delta,r4_geometry_source_fingerprint

ROOT=Path(__file__).resolve().parents[1]

def pinned(asset,base):
    path=(base/asset["path"]).resolve(strict=True)
    require(file_sha256(path)==asset["sha256"],"asset digest: "+str(path))
    return path

def receipt_source(q,sha):
    if q.get("kind")=="native_c2_bounded_early_even_warmstart":
        require(q.get("output_sha256")==sha and q.get("release_admitted") is False,
                "repaired C2 receipt identity")
        return "repaired_c2"
    if q.get("student_candidate_sha256")==sha and q.get("candidate_only") is True:
        return "historical_student_candidate"
    raise ValueError("receipt does not bind our historical language student")

def recover(s,base):
    require(s["schema"]=="x369.p0-recovery.v1","recovery schema")
    source_identity(ROOT,s["source_head"])
    p={k:pinned(s[k],base) for k in ("checkpoint","receipt","tokenizer","train_ids","dev_ids")}
    cfg=pinned(s["config"],base) if s.get("config") else None
    q=strict_json(p["receipt"].read_bytes())
    kind=receipt_source(q,s["checkpoint"]["sha256"])
    model=load_model(p["checkpoint"],cfg)
    if kind=="repaired_c2":
        require(model.cfg.moe_route_geometry=="c2_invariant" and model.cfg.moe_guarded_ffn
                and model.cfg.moe_late_history_cap==q["history_cap"]
                and model.cfg.moe_even_layer0_scale==q["layer0_even_scale"]
                and model.cfg.moe_even_layer1_scale==q["layer1_even_scale"],
                "repair configuration mismatch")
    original_digest=model_digest(model)
    r4=None
    if s.get("r4") is not None:
        require(kind=="repaired_c2","R4 needs repaired C2 source")
        a=s["r4"]
        receipt=pinned(a["receipt"],base);delta=pinned(a["delta"],base)
        jsonl=pinned(a["native_jsonl"],base)
        r=strict_json(receipt.read_bytes())
        require(r.get("kind")=="x369_r4b_original_slr_three_capacity_matched_development"
            and r.get("repaired_c2_checkpoint_sha256")==s["checkpoint"]["sha256"]
            and r.get("source_repair_receipt_sha256")==s["receipt"]["sha256"]
            and r.get("geometry_source_sha256")==r4_geometry_source_fingerprint()
            and r.get("F5_raw_or_reserved_opened") is False
            and r.get("R4_scientific_release_admitted") is False
            and r.get("development_selection_only") is True,"R4 receipt identity")
        arms=[x for x in r["arms"] if x["geometry"]==a["geometry"] and x["seed"]==a["seed"]]
        require(len(arms)==1,"explicit unique historical arm")
        arm=arms[0]
        require(arm.get("fitted_delta_sha256")==a["delta"]["sha256"]
            and arm.get("saved_delta_replay_same_device_verified") is True,"historical fitted delta identity")
        saved=torch.load(delta,map_location="cpu",weights_only=True)
        require(saved["geometry"]==a["geometry"] and saved["seed"]==a["seed"]
                and saved["selected_development_step"]==arm["best_step"],"delta selection")
        # Original restorer checks both original source hashes and exact
        # geometry code. JSONL is hashed only for historical provenance;
        # it is not a prerequisite to ordinary corpus learning.
        model=restore_residual_delta(model,saved,source_sha256=s["checkpoint"]["sha256"],
            source_jsonl_sha256=a["native_jsonl"]["sha256"])
        r4=dict(receipt_sha256=a["receipt"]["sha256"],delta_sha256=a["delta"]["sha256"],
            source_jsonl_sha256=a["native_jsonl"]["sha256"],geometry=a["geometry"],seed=a["seed"],
            historical_selected_step=arm["best_step"])
    mode_contract(model,s["run"]["mode"])
    validate_data(model,p,s["run"])
    lineage=dict(kind=kind,original_checkpoint_sha256=s["checkpoint"]["sha256"],
        original_receipt_sha256=s["receipt"]["sha256"],original_model_sha256=original_digest,
        recovered_model_sha256=model_digest(model),r4=r4,
        historical_optimizer_resume=False,reason="historical candidate/repair/delta is weight-only warm start",
        historical_quality_promoted=False,tokenizer_compatibility="operator-confirmed mapping required")
    # Reopen all pinned assets before publication.
    for k,path in p.items():require(file_sha256(path)==s[k]["sha256"],"asset changed")
    if cfg:require(file_sha256(cfg)==s["config"]["sha256"],"config changed")
    if r4:
        for k in ("receipt","delta","native_jsonl"):pinned(s["r4"][k],base)
    source_identity(ROOT,s["source_head"])
    return model,p,lineage

def run(spec,output):
    s=strict_json(spec.read_bytes());model,p,lineage=recover(s,spec.resolve().parent)
    output.mkdir(parents=True,exist_ok=False)
    cp=output/"recovered_dashi_language.pt"
    payload=dict(model_state_dict=to_cpu_tree(model.state_dict()),
        config=dataclasses.asdict(model.cfg),p0_recovery=lineage)
    with cp.open("xb") as f:torch.save(payload,f)
    reopened=load_model(cp)
    require(same_tree(reopened.state_dict(),payload["model_state_dict"])
        and dataclasses.asdict(reopened.cfg)==payload["config"],"recovery reload")
    out={**s["run"],"schema":"x369.p0-active.v1","source_head":s["source_head"],
        "teacher":{"path":str(cp.resolve()),"sha256":file_sha256(cp)},"config":None,
        "initialization":"warm","use_resonator":False}
    for k in ("tokenizer","train_ids","dev_ids"):
        out[k]={"path":str(p[k]),"sha256":s[k]["sha256"]}
    admission(out,output.resolve())
    exclusive_json(output/"p0-spec.json",out)
    exclusive_json(output/"recovery.json",dict(lineage=lineage,output_sha256=out["teacher"]["sha256"],
        source_head=s["source_head"],native_forward_executed=False,release_admitted=False))
    print(json.dumps(dict(status="recovered_weight_warm_start",spec=str(output/"p0-spec.json"),
        geometry=model.cfg.moe_route_geometry,historical_optimizer_resume=False)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();run(a.spec,a.output)
if __name__=="__main__":main()
