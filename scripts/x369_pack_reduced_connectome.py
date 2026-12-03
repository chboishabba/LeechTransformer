"""Compile signed E8 wave tile packets once; cold residual stays separate.
No dev/test selection in this stage, no source or reduced parity claimed.
"""
import argparse
from pathlib import Path
import torch
from scripts.x369_plato_local import digest,atomic_save
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import split_tiles
from models.x369_dyadic_e8_tiles import encode,decode,reopen,payload,archive_words,restore_archive


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--chart",type=Path,required=True)
    p.add_argument("--chart-sha",required=True)
    p.add_argument("--hot",type=Path,required=True);p.add_argument("--cold",type=Path,required=True)
    p.add_argument("--keep-m",type=int,required=True);p.add_argument("--keep-c",type=int,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--dyadic-archive",type=Path,
        help="optional separately retained E8 lattice words and exact corrections")
    a=p.parse_args()
    paths=[a.hot,a.cold]+([a.dyadic_archive] if a.dyadic_archive else [])
    if len({p.resolve() for p in paths})!=len(paths) or any(p.exists() for p in paths):raise ValueError("exclusive artifacts")
    if digest(a.chart)!=a.chart_sha:raise ValueError("chart bytes")
    if torch.device(a.device).type=="cuda":assert_gpu()
    v=torch.load(a.chart,map_location="cpu",weights_only=True,mmap=True)
    if v["schema"]!="cns.compact.embodied.v1":raise ValueError("chart schema")
    c=v["chart"]
    hot={};cold={};archive={};quantization={}
    for k,keep in (("M",a.keep_m),("C",a.keep_c)):
        h,r=split_tiles(c[k].to(a.device),keep)
        if a.dyadic_archive:
            original=h["values"]
            packed,residual=encode(original)
            if not torch.equal(reopen(packed,residual).view(torch.int32),original.contiguous().view(torch.int32)):
                raise ValueError("dyadic word reconstruction")
            h["values"]=decode(packed["code"],packed["exponent"])
            exact_archive=archive_words(original,packed)
            if not torch.equal(restore_archive(packed,exact_archive).view(torch.int32),original.cpu().contiguous().view(torch.int32)):
                raise ValueError("exact archive reconstruction")
            quantization[k]=dict(hot_payload=payload(packed),cold_payload=len(exact_archive["payload"]),
                cold_mode=exact_archive["mode"],sparse_xor_payload=payload(residual),
                original_payload=original.numel()*original.element_size(),
                error_frobenius=float((h["values"].double()-original.double()).norm()))
            archive[k]=dict(ids=h["ids"].cpu(),packed={key:v.cpu() for key,v in packed.items()},
                exact_archive=exact_archive)
        hot[k]={key:val.cpu() if isinstance(val,torch.Tensor) else val for key,val in h.items()}
        cold[k]={key:val.cpu() if isinstance(val,torch.Tensor) else val for key,val in r.items()}
    if a.dyadic_archive:
        atomic_save(a.dyadic_archive,dict(schema="cns.compact.dyadic-e8.v1",chart_sha=a.chart_sha,tiles=archive))
    atomic_save(a.cold,dict(schema="cns.compact.cold.v1",chart_sha=a.chart_sha,tiles=cold))
    atomic_save(a.hot,dict(schema="cns.compact.hot.v1",chart_sha=a.chart_sha,
        source_sha=v["source_sha"],source=v["source"],basis_sha=v["basis_sha"],
        ports=v["ports"],ports_sha=v["ports_sha"],cold_sha=digest(a.cold),
        tiles=hot,**{k:c[k] for k in ("B","R","H","D","P") if k in c},source_parity=False,
        quantization=quantization,dyadic_archive_sha=digest(a.dyadic_archive) if a.dyadic_archive else None))
    print(dict(hot_sha=digest(a.hot),cold_sha=digest(a.cold),
               hot_bytes=a.hot.stat().st_size,cold_bytes=a.cold.stat().st_size))

if __name__=="__main__":main()
