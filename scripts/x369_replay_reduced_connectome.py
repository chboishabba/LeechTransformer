"""Offline full-source comparator for a compact embodied chart.

Full source is mmap host storage; one bounded edge chunk on device.
Policy runtime does not import this comparator. Replay explicitly supplied
train/dev sensory trajectories; no solver, target labels or adaptive fit.
Numerical diagnostic only; no universal or heldout maze acceptance.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import digest
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import ReducedConnectome,from_wave,to_wave,split_tiles


def load(path,sha):
    if digest(path)!=sha:raise ValueError("artifact hash")
    return torch.load(path,map_location="cpu",weights_only=True,mmap=True)


@torch.no_grad()
def source_step(x,u,sensors,rows,cols,weights,alpha,chunk,*,deadline=None,overlay=None):
    """One original-carrier transition, bounded source chunks.
    Optional immutable effective-weight overlay uses exact source edge IDs.
    """
    d=torch.zeros_like(x).index_copy(0,sensors,u);v=torch.zeros_like(x)
    for lo in range(0,rows.numel(),chunk):
        if deadline is not None and time.monotonic()>=deadline:raise TimeoutError("source transition budget")
        hi=min(lo+chunk,rows.numel())
        rr=rows[lo:hi].to(x.device);cc=cols[lo:hi].to(x.device);w=weights[lo:hi].to(x.device)
        if overlay is not None:
            ids,after=overlay
            l=int(torch.searchsorted(ids,lo));h=int(torch.searchsorted(ids,hi))
            if h>l:
                w=w.clone();w[ids[l:h].to(x.device)-lo]=after[l:h].to(x.device)
        v.index_add_(0,rr,w[:,None]*x[cc])
    return (1-alpha)*x+alpha*torch.tanh(v+d)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("source","basis","hot","trace","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("source","basis","hot","trace"):p.add_argument("--"+k+"-sha",required=True)
    p.add_argument("--chart",type=Path);p.add_argument("--chart-sha")
    p.add_argument("--device",default="cuda")
    p.add_argument("--edge-chunk",type=int,default=65536)
    a=p.parse_args()
    if a.edge_chunk<1 or (a.chart is None)!=(a.chart_sha is None):raise ValueError("edge chunk/chart identity")
    if torch.device(a.device).type=="cuda":assert_gpu()
    s=load(a.source,a.source_sha);b=load(a.basis,a.basis_sha);h=load(a.hot,a.hot_sha)
    if (s["schema"]!="dashi.cns.lila.transport.v1" or b["schema"]!="cns.compact.basis.v1"
            or h["schema"]!="cns.compact.hot.v1" or b["source_sha"]!=a.source_sha
            or h["source_sha"]!=a.source_sha or h["basis_sha"]!=a.basis_sha
            or h["source"]!=s["identity"]):raise ValueError("source binding")
    if digest(a.trace)!=a.trace_sha:raise ValueError("trace bytes")
    trace=json.loads(a.trace.read_bytes())
    if trace["split"] not in ("train","dev") or not trace["drives"]:raise ValueError("calibration trace")
    tiles={k:{key:v.to(a.device) if isinstance(v,torch.Tensor) else v for key,v in t.items()} for k,t in h["tiles"].items()}
    core=ReducedConnectome(tiles["M"],tiles["C"],*(h[k].to(a.device) for k in ("B","R","H")),
        alpha=s["identity"]["alpha"],source_identity=a.hot_sha,
        **{k:h[k].to(a.device) for k in ("D","P") if k in h})
    full=None;zf=None
    if a.chart is not None:
        c=load(a.chart,a.chart_sha)
        if (c["schema"]!="cns.compact.embodied.v1" or h["chart_sha"]!=a.chart_sha
                or c["source_sha"]!=a.source_sha or c["basis_sha"]!=a.basis_sha
                or c["ports"]!=h["ports"] or c["source"]!=h["source"]):
            raise ValueError("full reduced comparator identity")
        chart={k:v.to(a.device) for k,v in c["chart"].items()}
        k=(core.n//8)**2
        full=ReducedConnectome(split_tiles(chart["M"],k)[0],split_tiles(chart["C"],k)[0],
            *(chart[k] for k in ("B","R","H")),alpha=core.alpha,source_identity=a.chart_sha,
            **{k:chart[k] for k in ("D","P") if k in chart})
        zf=full.reset()
    q=b["basis"]["Q"].to(a.device)
    order=s["order"];inv=torch.empty_like(order);inv[order]=torch.arange(order.numel())
    def addr(ids):
        if not ids or any(type(i)is not int or not 0<=i<order.numel() for i in ids):raise ValueError("port address")
        return inv[torch.tensor(ids)].to(a.device)
    sensors=addr(h["ports"]["sensors"]);motors=[addr(g) for g in h["ports"]["motors"]];readback=addr(h["ports"]["readback"])
    x=q.new_zeros((q.shape[0],1));z=core.reset();rows=s["rows"];cols=s["cols"];weights=s["weights"]
    if q.dtype!=weights.dtype:raise ValueError("source dtype")
    alpha=core.alpha;records=[];start=time.monotonic()
    for i,drive in enumerate(trace["drives"]):
        u=q.new_tensor(drive).reshape(-1,1)
        if u.shape[0]!=sensors.numel() or not torch.isfinite(u).all():raise ValueError("finite declared drive")
        projected_before=q.T@x if full is not None else None
        x=source_step(x,u,sensors,rows,cols,weights,alpha,a.edge_chunk)
        z,y=core.sensor_step(z,u)
        y0=torch.stack([x[g].mean(0) for g in motors])
        approx=q@from_wave(z.T).T
        err=(y-y0).abs().max()
        sorted_y=y0[:,0].sort(descending=True).values
        rec=dict(step=i+1,state_max_error=float((approx-x).abs().max()),
            motor_max_error=float(err),readback_max_error=float((core.read_state(z)-x[readback].T).abs().max()),
            action_agreement=bool(y.argmax()==y0.argmax()),
            margin_sufficient=bool(sorted_y[0]-sorted_y[1]>2*err))
        if full is not None:
            p0=to_wave(projected_before.T).T
            local,_=full.sensor_step(p0,u)
            zf,yf=full.sensor_step(zf,u)
            px=q.T@x
            # Measured separate defects; all comparisons include their
            # native arithmetic. Not additive certified norm budgets.
            rec.update(source_projection_max=float((q@px-x).abs().max()),
                projected_one_step_defect=float((from_wave(local.T).T-px).abs().max()),
                full_reduced_trajectory_error=float((from_wave(zf.T).T-px).abs().max()),
                hot_vs_full_reduced_state_error=float((z-zf).abs().max()),
                hot_vs_full_reduced_motor_error=float((y-yf).abs().max()))
        records.append(rec)
        elapsed=time.monotonic()-start
        print(json.dumps(dict(rec,rate=(i+1)/max(elapsed,1e-9),
            eta=elapsed*(len(trace["drives"])-i-1)/(i+1)),allow_nan=False),flush=True)
    with a.output.open("x") as f:json.dump(dict(schema="cns.compact.replay.v1",
        source_sha=a.source_sha,basis_sha=a.basis_sha,hot_sha=a.hot_sha,trace_sha=a.trace_sha,
        split=trace["split"],records=records,seconds=time.monotonic()-start,
        chart_sha=a.chart_sha,decomposed_diagnostic=full is not None,
        universal_parity=False,maze_acceptance=False),f,allow_nan=False,indent=2)

if __name__=="__main__":main()
