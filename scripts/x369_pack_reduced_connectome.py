"""Compile signed E8 wave tile packets once; cold residual stays separate.
No dev/test selection in this stage, no source or reduced parity claimed.
"""
import argparse,json
from pathlib import Path
import torch
from scripts.x369_plato_local import digest,atomic_save
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import split_tiles,conjugate
from models.x369_connectome_directional_cut import demand_scores
from models.x369_shared_tile_action import share_exact
from models.x369_dyadic_e8_tiles import encode,decode,reopen,payload,archive_words,restore_archive


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--chart",type=Path,required=True)
    p.add_argument("--chart-sha",required=True)
    p.add_argument("--hot",type=Path,required=True);p.add_argument("--cold",type=Path,required=True)
    p.add_argument("--keep-m",type=int,required=True);p.add_argument("--keep-c",type=int,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--share-exact",action="store_true")
    p.add_argument("--demand-bank",type=Path);p.add_argument("--demand-bank-sha")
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
    hot={};cold={};archive={};quantization={};sharing={};scores=None
    if (a.demand_bank is None)!=(a.demand_bank_sha is None):raise ValueError("train demand bank identity")
    if a.demand_bank:
        if digest(a.demand_bank)!=a.demand_bank_sha:raise ValueError("demand bank bytes")
        entries=json.loads(a.demand_bank.read_bytes());seen=set()
        native={k:t.to(a.device) for k,t in c.items()}
        for entry in entries:
            p=(a.demand_bank.parent/entry["path"]).resolve()
            if digest(p)!=entry["sha256"] or entry["sha256"] in seen:raise ValueError("train word identity")
            seen.add(entry["sha256"]);t=json.loads(p.read_bytes())
            if t["split"]!="train" or not t["drives"]:raise ValueError("train-only tile demand")
            d=[native["M"].new_tensor(u).reshape(-1,1) for u in t["drives"]]
            q=demand_scores(native,d,v["source"]["alpha"])
            if scores is None:scores=q
            else:
                for k in q:scores[k]+=q[k]
        if scores is None:raise ValueError("empty demand bank")
    for k,keep in (("M",a.keep_m),("C",a.keep_c)):
        if scores is None:
            h,r=split_tiles(c[k].to(a.device),keep)
        else:
            m=conjugate(c[k].to(a.device));rank=m.shape[0];q=rank//8
            if not 0<=keep<=q*q:raise ValueError("tile budget")
            tiles=m.reshape(q,8,q,8).permute(0,2,1,3).reshape(q*q,8,8)
            order=scores[k].argsort(descending=True,stable=True)
            hi,lo=order[:keep].sort().values,order[keep:].sort().values
            h=dict(rank=rank,ids=hi,values=tiles[hi]);r=dict(rank=rank,ids=lo,values=tiles[lo],omitted_frobenius=float(tiles[lo].double().norm()))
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
        if a.share_exact:h,sharing[k]=share_exact(h)
        hot[k]={key:val.cpu() if isinstance(val,torch.Tensor) else val for key,val in h.items()}
        cold[k]={key:val.cpu() if isinstance(val,torch.Tensor) else val for key,val in r.items()}
    if a.dyadic_archive:
        atomic_save(a.dyadic_archive,dict(schema="cns.compact.dyadic-e8.v1",chart_sha=a.chart_sha,tiles=archive))
    atomic_save(a.cold,dict(schema="cns.compact.cold.v1",chart_sha=a.chart_sha,tiles=cold))
    atomic_save(a.hot,dict(schema="cns.compact.hot.v1",chart_sha=a.chart_sha,
        source_sha=v["source_sha"],source=v["source"],basis_sha=v["basis_sha"],
        ports=v["ports"],ports_sha=v["ports_sha"],cold_sha=digest(a.cold),
        tiles=hot,**{k:c[k] for k in ("B","R","H","D","P") if k in c},source_parity=False,
        anchors_sha=v.get("anchors_sha"),anchor_rank=v.get("anchor_rank",0),nonlinear_field=v.get("nonlinear_field","legacy_forced"),
        sharing=sharing,demand_bank_sha=a.demand_bank_sha,selection="directional_train" if scores is not None else "energy",quantization=quantization,dyadic_archive_sha=digest(a.dyadic_archive) if a.dyadic_archive else None))
    print(dict(hot_sha=digest(a.hot),cold_sha=digest(a.cold),
               hot_bytes=a.hot.stat().st_size,cold_bytes=a.cold.stat().st_size))

if __name__=="__main__":main()
