"""Compile signed E8 wave tile packets once; cold residual stays separate.
No dev/test selection in this stage, no source or reduced parity claimed.
"""
import argparse
from pathlib import Path
import torch
from scripts.x369_plato_local import digest,atomic_save
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import split_tiles


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--chart",type=Path,required=True)
    p.add_argument("--chart-sha",required=True)
    p.add_argument("--hot",type=Path,required=True);p.add_argument("--cold",type=Path,required=True)
    p.add_argument("--keep-m",type=int,required=True);p.add_argument("--keep-c",type=int,required=True)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if a.hot==a.cold or a.hot.exists() or a.cold.exists():raise ValueError("exclusive artifacts")
    if digest(a.chart)!=a.chart_sha:raise ValueError("chart bytes")
    if torch.device(a.device).type=="cuda":assert_gpu()
    v=torch.load(a.chart,map_location="cpu",weights_only=True,mmap=True)
    if v["schema"]!="cns.compact.embodied.v1":raise ValueError("chart schema")
    c=v["chart"]
    hot={};cold={}
    for k,keep in (("M",a.keep_m),("C",a.keep_c)):
        h,r=split_tiles(c[k].to(a.device),keep)
        hot[k]={key:val.cpu() if isinstance(val,torch.Tensor) else val for key,val in h.items()}
        cold[k]={key:val.cpu() if isinstance(val,torch.Tensor) else val for key,val in r.items()}
    atomic_save(a.cold,dict(schema="cns.compact.cold.v1",chart_sha=a.chart_sha,tiles=cold))
    atomic_save(a.hot,dict(schema="cns.compact.hot.v1",chart_sha=a.chart_sha,
        source_sha=v["source_sha"],source=v["source"],basis_sha=v["basis_sha"],
        ports=v["ports"],ports_sha=v["ports_sha"],cold_sha=digest(a.cold),
        tiles=hot,**{k:c[k] for k in ("B","R","H")},source_parity=False))
    print(dict(hot_sha=digest(a.hot),cold_sha=digest(a.cold),
               hot_bytes=a.hot.stat().st_size,cold_bytes=a.cold.stat().st_size))

if __name__=="__main__":main()
