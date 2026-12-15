"""CLI for paired initialized LILA compact closed-loop replay.
Full reduced chart and hot packet opened only as offline referees.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import digest,pinned
from scripts.x369_run_connectome_maze import open_maze_model
from scripts.x369_egocentric_maze import Maze,validate_splits
from models.x369_reduced_connectome import ReducedConnectome,split_tiles
from models.x369_connectome_closed_loop import paired_replay

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","chart","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("manifest","chart"):p.add_argument("--"+k+"-sha",required=True)
    p.add_argument("--index",type=int,required=True)
    p.add_argument("--readback-limit",type=float,required=True)
    a=p.parse_args();t=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha or digest(a.chart)!=a.chart_sha:
        raise ValueError("pinned artifacts")
    s=json.loads(a.manifest.read_bytes())
    if s["schema"]!="x369.connectome-maze.v1" or s["carrier"]!="compact":
        raise ValueError("compact initialized manifest")
    h=torch.load(pinned(a.manifest.parent,s["hot"]),map_location="cpu",weights_only=True,mmap=True)
    c=torch.load(a.chart,map_location="cpu",weights_only=True,mmap=True)
    if (c["schema"]!="cns.compact.embodied.v1" or h["chart_sha"]!=a.chart_sha
            or c["source_sha"]!=h["source_sha"] or c["ports"]!=h["ports"]
            or c["source"]!=h["source"]):raise ValueError("same source/chart/ports")
    ms=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0)) for m in s["mazes"]]
    validate_splits(ms)
    if not 0<=a.index<len(ms) or ms[a.index].split!="dev":raise ValueError("dev only")
    net=open_maze_model(s,a.manifest.parent).eval()
    device=net.core.B.device
    chart={k:v.to(device) for k,v in c["chart"].items()}
    n=chart["M"].shape[0];k=(n//8)**2
    full=ReducedConnectome(split_tiles(chart["M"],k)[0],split_tiles(chart["C"],k)[0],
        *(chart[k] for k in ("B","R","H")),alpha=net.core.alpha,source_identity=a.chart_sha,
        **{k:chart[k] for k in ("D","P") if k in chart}).eval()
    result=paired_replay(net,full,chart,ms[a.index],max_steps=s["max_steps"],
        readback_limit=a.readback_limit,carry=s["carry"])
    result.update(schema="cns.compact.closed-loop.v1",manifest_sha=a.manifest_sha,
        chart_sha=a.chart_sha,hot_sha=s["hot"]["sha256"],source_sha=h["source_sha"],
        index=a.index,split="dev",parameter_revision="initialization",seconds=time.monotonic()-t)
    with a.output.open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(dict(paid_prefix=result["paid_prefix"],stopped_unpaid=result["stopped_unpaid"],
        seconds=result["seconds"])),flush=True)

if __name__=="__main__":main()
