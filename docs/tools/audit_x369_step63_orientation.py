#!/usr/bin/env python3
"""CPU-only orientation diagnostic on the captured failed baseline, not HIP replay."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
WITNESS="19ca45161e1d34982f1913ffb10bb224e2c9e34c1f38f79d1be840e8d52eddf0"
MODEL="54d1aec680870571dc3c0c48375a3f8603cd23eee2461b19e803eaa41c7a4931"

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def need(ok,msg):
    if not ok:raise ValueError(msg)

def dot_report(x,h,w):
    import numpy as np
    z=np.concatenate((x,h)).astype(np.float32,copy=False)
    w=np.asarray(w,dtype=np.float32)
    need(z.shape==w.shape and np.isfinite(z).all() and np.isfinite(w).all(),"finite literal operands")
    terms=[Fraction(float(a))*Fraction(float(b)) for a,b in zip(z,w)]
    exact=sum(terms,Fraction(0));mass=sum(map(abs,terms),Fraction(0))
    # Standard conservative round-to-nearest dot bound, conditional on
    # no overflow/underflow. Not a bound on recurrent state differences.
    u=Fraction(1,2**24);k=2*len(terms);gamma=k*u/(1-k*u)
    bound=gamma*mass
    d=len(x);lanes=np.zeros(64,np.float32)
    for lane in range(64):
        for j in range(3*lane,d,192):
            a=np.float32(w[j]*x[j]);b=np.float32(w[j+1]*x[j+1]);c=np.float32(w[j+2]*x[j+2])
            lanes[lane]=np.float32(lanes[lane]+np.float32(np.float32(a+b)+c))
    k=32
    while k:
        lanes[:k]=lanes[:k]+lanes[k:2*k];k//=2
    partial=float(lanes[0]);v=lanes[0]
    for j in range(d):v=np.float32(v+np.float32(w[d+j]*h[j]))
    fallback=next((int(a>0)-int(a<0) for a in z if a!=0),0)
    def sg(a):return int(a>0)-int(a<0) if a!=0 else fallback
    return dict(exact_dot=float(exact),exact_dot_fraction=str(exact),sum_abs_products=float(mass),
        conditional_roundoff_bound=float(bound),strict_sign_margin_on_cpu_operands=abs(exact)>bound,
        exact_sign_with_fallback=sg(exact),nonfused_split_dot=float(v),nonfused_split_sign=sg(float(v)),
        input_partial=partial,zero_fallback=fallback,
        scope="CPU operands only; split nonfused simulation is not actual SPIR-V FMA or native recurrent state")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--witness",type=Path,required=True)
    p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args();need(1<=a.threads<=8,"bounded CPU threads")
    need(sha(a.witness)==WITNESS,"exact step63 host witness")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["HIP_VISIBLE_DEVICES"]=""
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import torch
    from torch.nn import functional as F
    from models.model import LeechGPT,LeechConfig
    from models.x369_fixed_recurrent_executor import set_mode
    from scripts.x369_source_acceptance import model_digest
    from scripts.x369_spv_learning import source_observe
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    w=torch.load(a.witness,map_location="cpu",weights_only=True)
    plan_path=a.spec.parent/"plan.json"
    need(sha(plan_path)=="59602816c66cd7ec4234e54638a248bc42d058439b5213d70cb41117393090d6","exact replay plan")
    plan=json.loads(plan_path.read_text())
    need(a.spec.name=="uninterrupted.json" and sha(a.spec)==plan["specs"]["uninterrupted"],"exact replay spec")
    spec=json.loads(a.spec.read_text())
    need(w["schema"]=="x369.failed-baseline-host-witness.v1" and w["step"]==63
        and w["model_sha256"]==MODEL and w["training_checkpoint"] is False
        and spec["recurrent_executor"]=="factored_bmm","exact witness and registered executor")
    m=LeechGPT(LeechConfig(**w["model_config"]))
    if "resonator.alpha" in w["cpu_mirror_state"]:m.attach_resonator()
    m.load_state_dict(w["cpu_mirror_state"],strict=True);m.eval()
    need(model_digest(m)==MODEL and not torch.cuda.is_initialized(),"exact CPU mirror")
    set_mode(m,spec["recurrent_executor"])
    source=w["source_routes"];native=w["native"]["routes"];sites={}
    for j,((ids,signs),(ni,ns)) in enumerate(zip(source,native)):
        bad=(ids!=ni).any(-1)|(signs!=ns).any(-1)
        if bad.any():sites[j]={tuple(v) for v in bad.nonzero().tolist()}
    captures=[];counts={}
    def observer(j,moe):
        def observe(x,h,ids,weights,selected,next_h):
            t=counts.get(j,0);counts[j]=t+1
            for row,site in sorted(sites[j]):
                if site!=t:continue
                z=torch.cat((x[:,None,:].expand_as(h),h),-1)
                score=2*F.linear(z,moe.orientation.weight,None)
                for e in sorted(set(source[j][0][row,t].tolist()+native[j][0][row,t].tolist())):
                    r=dot_report(x[row].numpy(),h[row,e].numpy(),moe.orientation.weight[0].detach().numpy())
                    captures.append(dict(layer=j,row=row,site=t,expert=e,
                        captured_hip_ids=source[j][0][row,t].tolist(),captured_hip_signs=source[j][1][row,t].tolist(),
                        captured_native_ids=native[j][0][row,t].tolist(),captured_native_signs=native[j][1][row,t].tolist(),
                        cpu_selected_ids=ids[row].tolist(),cpu_orientation_score=float(score[row,e,0]),
                        **r))
        return observe
    try:
        for j in sites:
            moe=m.blocks[j].moe
            need(not hasattr(moe,"_selected_credit_observer"),"existing observer must not be replaced")
            moe._selected_credit_observer=observer(j,moe)
        with torch.no_grad():
            objective,routes=source_observe(m,(*w["tokens"],None,None,None))
    finally:
        for j in sites:
            del m.blocks[j].moe._selected_credit_observer
    need(not torch.cuda.is_initialized() and model_digest(m)==MODEL,"read-only CPU replay")
    report=dict(schema="x369.step63-cpu-orientation-audit.v1",witness_sha256=WITNESS,model_sha256=MODEL,
        cpu_objective=float(objective[0]),cpu_ce=float(objective[1]),cpu_targets=int(objective[2]),
        cpu_vs_captured_hip=[dict(layer=j,ids_exact=bool(np.array_equal(a,source[j][0].numpy())),
            signs_exact=bool(np.array_equal(b,source[j][1].numpy()))) for j,(a,b) in enumerate(routes)],
        captures=captures,gpu_executed=False,lease_modified=False,
        scope="CPU structural replay only; no claim of actual HIP or native state/score identity")
    print(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":main()
