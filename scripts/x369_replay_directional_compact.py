"""Pinned native directional replay plus optional independent exact interval referee.
Same open-loop input word for the two paths. No full-source or closed-loop claim.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import digest
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import ReducedConnectome
from models.x369_connectome_directional_cut import replay_box
from scripts.x369_exact_compact_interval import replay,compare_native

def load(path,sha):
    if digest(path)!=sha:raise ValueError("pinned packet")
    return torch.load(path,map_location="cpu",weights_only=True,mmap=True)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("chart","hot","trace","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("chart","hot","trace"):p.add_argument("--"+k+"-sha",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--readback-limit",type=float,required=True)
    p.add_argument("--exact-bits",type=int)
    p.add_argument("--operation-budget",type=int,default=5_000_000)
    a=p.parse_args();start=time.monotonic()
    if torch.device(a.device).type=="cuda":assert_gpu()
    c=load(a.chart,a.chart_sha);h=load(a.hot,a.hot_sha)
    if (c["schema"]!="cns.compact.embodied.v1" or h["schema"]!="cns.compact.hot.v1"
            or h["chart_sha"]!=a.chart_sha or h["source_sha"]!=c["source_sha"]
            or h["source"]!=c["source"] or h["ports"]!=c["ports"]):
        raise ValueError("same chart/source binding")
    if digest(a.trace)!=a.trace_sha:raise ValueError("trace bytes")
    t=json.loads(a.trace.read_bytes())
    if t["split"]!="dev" or not t["drives"]:raise ValueError("dev drive word")
    chart={k:v.to(a.device) for k,v in c["chart"].items()}
    tiles={k:{key:v.to(a.device) if isinstance(v,torch.Tensor) else v for key,v in q.items()}
           for k,q in h["tiles"].items()}
    core=ReducedConnectome(tiles["M"],tiles["C"],*(h[k].to(a.device) for k in ("B","R","H")),
        alpha=h["source"]["alpha"],source_identity=a.hot_sha,
        **{k:h[k].to(a.device) for k in ("D","P") if k in h}).eval()
    drives=[core.B.new_tensor(u).reshape(-1,1) for u in t["drives"]]
    _,_,rows=replay_box(core,chart,drives,core.reset(),readback_limit=a.readback_limit)
    exact=None
    if a.exact_bits is not None:
        # Stored original compact words are the reference, not a second
        # floating wave transform. Use the identical rounded input words.
        ref=replay({k:v.cpu().tolist() for k,v in chart.items()},
            [u[:,0].cpu().tolist() for u in drives],alpha=core.alpha,bits=a.exact_bits,
            operation_budget=a.operation_budget)
        exact=compare_native(ref,rows)
    result=dict(schema="cns.compact.directional.v1",source_sha=c["source_sha"],
        chart_sha=a.chart_sha,hot_sha=a.hot_sha,trace_sha=a.trace_sha,
        records=rows,exact_real_reference=exact,exact_bits=a.exact_bits,
        readback_limit=a.readback_limit,full_source_certified=False,
        closed_loop_certified=False,seconds=time.monotonic()-start)
    with a.output.open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(dict(seconds=result["seconds"],steps=len(rows),
        directional_paid=sum(r["paid"] for r in rows),
        exact_action_paid=None if exact is None else sum(r["action_paid"] for r in exact))),flush=True)

if __name__=="__main__":main()
