"""Native dense LILA checkpoint evaluation on fixed independent token windows.

Reuse the original strict dense loader and token validator. Probe selected
actual layer outputs; coordinate triads are not independent task characters.
No training, router claim (dense source), or model selection.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scripts.gfx803_moe_gpu_gate import file_sha256
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.lila_dense_training_parity import load_dense_teacher,validate_tokens
from scripts.x369_phase_geometry import triad_phase

def geometry(x):
    # Small fixed sample only; CPU diagnostic after actual GPU forward.
    a=x.detach().reshape(-1,x.shape[-1]).cpu().double()
    if not torch.isfinite(a).all():raise ValueError("nonfinite layer probe")
    center=a-a.mean(0,keepdim=True);gram=center@center.T
    eig=torch.linalg.eigvalsh(gram).clamp_min(0)
    total=float(eig.sum());squares=float(eig.square().sum())
    out=dict(samples=len(a),width=a.shape[-1],centered_energy=total,
             effective_rank=total*total/squares if squares else None,
             gram_eigenvalues=eig.tolist())
    if a.shape[-1]%3==0:
        t=a.reshape(len(a),-1,3);z=triad_phase(t)
        out["coordinate_triad"]=dict(dc=t.mean(-1).tolist(),real=z.real.tolist(),
                imag=z.imag.tolist(),power=z.abs().square().tolist(),
                zero_amplitude=(z.abs()==0).tolist(),task_character_identified=False)
    return out

@torch.no_grad()
def evaluate(model,rows,batch,device,probe_rows=2,probe_tokens=16):
    model.eval();validate_tokens(rows,model,1)
    if min(batch,probe_rows,probe_tokens)<1:raise ValueError("positive probe scope")
    loss=0.;correct=0;n=0
    for i in range(0,len(rows),batch):
        x=torch.as_tensor(rows[i:i+batch].copy(),device=device,dtype=torch.long)
        y=model(x)[0][:,:-1];target=x[:,1:]
        if not torch.isfinite(y).all():raise ValueError("nonfinite logits")
        loss+=float(F.cross_entropy(y.flatten(0,1),target.flatten(),reduction="sum"))
        correct+=int((y.argmax(-1)==target).sum());n+=target.numel()
    # Separate fixed, prefix-preserving probe; no hooks during quality timing.
    probes={};hooks=[]
    def capture(i):
        def hook(_m,_args,out):
            probes[str(i)]=geometry(out[0][:,:probe_tokens])
        return hook
    try:
        for i,block in enumerate(model.blocks):hooks.append(block.register_forward_hook(capture(i)))
        x=torch.as_tensor(rows[:probe_rows,:probe_tokens].copy(),device=device,dtype=torch.long)
        model(x)
    finally:
        for h in hooks:h.remove()
    return dict(target_tokens=n,ce_nats=loss/n,perplexity=math.exp(loss/n),top1_correct=correct,
                layer_probes=probes,router_measured=False,task_phase_certified=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","config","ids","output"):
        p.add_argument("--"+k,type=Path,required=k!="config")
    for k in ("checkpoint","config","ids"):
        p.add_argument("--"+k+"-sha256",required=k!="config")
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--probe-rows",type=int,default=2)
    p.add_argument("--probe-tokens",type=int,default=16)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError("fresh receipt required")
    if (file_sha256(a.checkpoint)!=a.checkpoint_sha256 or file_sha256(a.ids)!=a.ids_sha256
        or bool(a.config)!=bool(a.config_sha256)
        or (a.config and file_sha256(a.config)!=a.config_sha256)):
        raise ValueError("input identity")
    gpu=assert_gpu();model=load_dense_teacher(a.checkpoint,a.config).to("cuda:0")
    rows=np.load(a.ids,allow_pickle=False)
    r=evaluate(model,rows,a.batch,"cuda:0",a.probe_rows,a.probe_tokens)
    if file_sha256(a.checkpoint)!=a.checkpoint_sha256 or file_sha256(a.ids)!=a.ids_sha256:
        raise ValueError("source changed")
    r.update(schema="x369.dense-corpus-eval.v1",checkpoint_sha256=a.checkpoint_sha256,
             config_sha256=a.config_sha256,ids_sha256=a.ids_sha256,gpu=gpu,
             probe_rows=a.probe_rows,probe_tokens=a.probe_tokens,
             training_steps=0,release_admitted=False,
             bpc_reported=False,reason_no_bpc="token windows lack exact byte coverage")
    with a.output.open("x",encoding="utf-8") as f:json.dump(r,f,sort_keys=True,allow_nan=False)

if __name__=="__main__":main()
