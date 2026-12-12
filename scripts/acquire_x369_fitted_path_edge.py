#!/usr/bin/env python3
"""Attach one authenticated-export R4 development edge to native path fields.
Run at the source revision matching the export fingerprint, with this sidecar
and its non-fingerprint donors available. No checkpoint migration, no fitting,
no F5, no silent CPU fallback, no native throughput or compression claim.
"""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from models.x369_fitted_path_edge import acquire_edge,reopen_tensor
from scripts.verify_x369_r4_source_probe_authority import sha256,verify_original_probe_authority

def run(args):
    import torch
    from models.history_orbit_moe import HistoryOrbitMoE
    from models.x369_fair_c3_residual import r4_geometry_source_fingerprint
    from scripts.probe_x369_r4_kink_checkpoint import source_tensor,load_original
    from scripts.x369_r4_execution_device import resolve_device,runtime,tensor_bytes
    from scripts.x369_source_future_acceptance import future_acceptance
    from scripts.x369_future_realization import verify_realization,replay_separator
    files=(args.checkpoint,args.input,args.layer_receipt)
    if any(not p.is_file() for p in files):raise FileNotFoundError("original source export assets required")
    if args.output.exists():raise FileExistsError("never overwrite a source edge receipt")
    initial=tuple(sha256(p) for p in files)
    if initial[2]!=args.receipt_sha256:raise ValueError("source receipt SHA mismatch")
    rec=json.loads(args.layer_receipt.read_text(encoding="utf8"))
    req=json.loads(args.input.read_text(encoding="utf8"))
    fp=r4_geometry_source_fingerprint()
    if fp!=rec.get("original_R4_geometry_source_sha256"):
        raise ValueError("historical R4 fingerprint mismatch: use original source revision, not a bypass")
    if req.get("source_record_split")!="development" or req.get("original_observed_load")!=1 or not req.get("source_activation_tensor_sha256"):
        raise ValueError("actual original development activation required")
    cfg=req["model"]
    allowed={"d_model","num_experts","top_k","expert_width","temperature","route_geometry","transition_rank","router_selection"}
    if set(cfg)-allowed or cfg.get("route_geometry")!="c2_c3_residual" or cfg.get("router_selection")!="topk":
        raise ValueError("coherent C3 original source only")
    dt={"float32":torch.float32,"float64":torch.float64}[req["dtype"]]
    cap=req["history_cap"]
    if cap is not None and (type(cap) not in (float,int) or not math.isfinite(cap) or cap<=0):raise ValueError("invalid source cap")
    model=HistoryOrbitMoE(**cfg).to(dtype=dt).eval()
    model.history_cap=cap
    x=source_tensor(req["base_x"],(model.d_model,),dt).unsqueeze(0)
    h=source_tensor(req["history"],(model.num_experts,model.d_model),dt).unsqueeze(0)
    dev=resolve_device(args.device)
    authority=verify_original_probe_authority(args.checkpoint,args.input,req,h,args.layer_receipt,activation=x,device=dev)
    if authority.get("source_input_bound_to_original_R4_export") is not True:raise ValueError("unbound source")
    load_original(args.checkpoint,model,"")
    model=model.to(dev);x=x.to(dev);h=h.to(dev)
    edge=acquire_edge(model,x,h)
    future=None
    if args.future_budget:
        # Only a fixed captured activation is admitted. This is a local
        # recurrent input word, NOT the full GPT on-policy token trajectory.
        shape=tuple(h.shape);seed=tensor_bytes(h)
        def reopen(raw):return torch.frombuffer(bytearray(raw),dtype=dt).reshape(shape)
        def chart(raw):
            return tuple(int(v) for v in torch.sign(reopen(raw)).reshape(-1).tolist())
        def step(raw,u):
            if u!="captured_x":raise ValueError("unknown control")
            e=acquire_edge(model,x,reopen(raw).to(dev))
            p=e["paths"]
            obs=(e["ids"],)+tuple(tensor_bytes(reopen_tensor(p[k])) for k in
                ("signs","weights","output","selected_output"))
            return obs,tensor_bytes(reopen_tensor(p["next_history"]))
        controls=("captured_x",)
        future=future_acceptance((seed,),controls,step,chart,budget=args.future_budget,
                                 seconds=args.future_seconds,export_realization=True)
        if "realization" in future:
            # The compiler checks table consistency; this additional call
            # replays independently from the actual source callbacks.
            future["source_replay"]=verify_realization(future["realization"],(seed,),controls,chart,step)
        sep=future.get("shortest_pair_separator") or future.get("observed_direct_separator")
        if sep:future["source_separator_replay"]=replay_separator(sep,(seed,),controls,chart,step)
    if initial!=tuple(sha256(p) for p in files) or fp!=r4_geometry_source_fingerprint():
        raise RuntimeError("source identity changed during acquisition")
    out=dict(schema="x369_fitted_path_edge_v1",authority=authority,
             source_export_receipt_sha256=initial[2],source_geometry_sha256=fp,
             runtime=runtime(dev),history_revision=req["history_revision"],edge=edge,
             future=future,future_scope="fixed captured activation, sign chart, raw selected observations",
             independent_source_authentication=False,learned_operator_compiled=False,
             fitted_native_equivalence_certified=False,compression_certified=False,
             gpu_throughput_certified=False)
    # Local receipt contains latent tensors: do not publish raw contents.
    with args.output.open("x",encoding="utf8") as f:json.dump(out,f,allow_nan=False,separators=(",",":"))
    return out

def main():
    p=argparse.ArgumentParser()
    for name in ("checkpoint","input","layer-receipt","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--receipt-sha256",required=True)
    p.add_argument("--device",choices=("cpu","gfx803"),default="cpu")
    p.add_argument("--future-budget",type=int,default=0)
    p.add_argument("--future-seconds",type=float,default=80)
    a=p.parse_args()
    if not 0<=a.future_budget<=4096 or not 0<a.future_seconds<=90:p.error("invalid future budget")
    run(a)
if __name__=="__main__":main()
