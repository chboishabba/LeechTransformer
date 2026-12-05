"""Export actual learned sampled-row deltas, not omitted cold tiles.
Fixed POD/DEIM basis writeback target only; no claim of full learned core
equivalence. M and the compiled ports must remain unchanged.
"""
import argparse,json
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save
from scripts.x369_reverse_campaign import restore,SCHEMA
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import from_wave

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.source-writeback-target.v1":raise ValueError("writeback contract")
    mp=pinned(base,s["reverse_manifest"]);m=json.loads(mp.read_bytes())
    if m["schema"]!="x369.reverse-campaign.v1" or m.get("train_core_scope")!="sampled_C_only":
        raise ValueError("fixed sampled-row learning experiment")
    def load(ref):return torch.load(pinned(base,ref),map_location="cpu",weights_only=True,mmap=True)
    start,final=load(s["initial"]),load(s["learned"])
    for q,rev in ((start,0),(final,len(m["schedule"]))):
        if (q["schema"]!=SCHEMA or q["manifest_sha"]!=s["reverse_manifest"]["sha256"] or q["revision"]!=rev
                or q.get("train_core_scope")!="sampled_C_only"
                or q["architecture"]["source_identity"]!=m["compact"]["hot"]["sha256"]):
            raise ValueError("same completed compact recipient")
    if start["architecture"]!=final["architecture"]:raise ValueError("same native chart architecture")
    hot=torch.load(pinned(mp.parent,m["compact"]["hot"]),map_location="cpu",weights_only=True,mmap=True)
    chart=load(s["chart"])
    if (hot["schema"]!="cns.compact.hot.v1" or chart["schema"]!="cns.compact.embodied.v1"
            or hot["source_sha"]!=chart["source_sha"] or hot["basis_sha"]!=chart["basis_sha"]
            or hot["ports"]!=chart["ports"] or hot["source_sha"]!=m["compact"]["connectome"]["sha256"]):
        raise ValueError("same original fixed-basis chart")
    assert_gpu()
    x=restore(start,"cuda:0").core;y=restore(final,"cuda:0").core
    for k in ("B","ports","H","D","P"):
        if (getattr(x,k) is None)!=(getattr(y,k) is None) or (getattr(x,k) is not None and not torch.equal(getattr(x,k),getattr(y,k))):
            raise ValueError("non-source compiled port change")
    I=torch.eye(x.n,device=x.B.device,dtype=x.B.dtype)
    if not torch.equal(x.M(I),y.M(I)):raise ValueError("M not writable in fixed basis")
    dc=y.C(I)-x.C(I)
    delta=from_wave(from_wave(dc).T).T.double().cpu()
    orig=chart["chart"]
    if delta.shape!=orig["C"].shape or "D" not in orig:raise ValueError("sample and sensor rows")
    target=orig["C"].double()+delta
    if not bool(torch.isfinite(target).all()):raise ValueError("finite target")
    atomic_save(a.output,dict(schema="malecns.sampled-writeback-target.v1",
        source_sha=chart["source_sha"],basis_sha=chart["basis_sha"],ports=chart["ports"],
        ports_sha=chart["ports_sha"],chart_sha=s["chart"]["sha256"],
        initial_sha=s["initial"]["sha256"],learned_sha=s["learned"]["sha256"],
        reverse_manifest_sha=s["reverse_manifest"]["sha256"],C=target,D=orig["D"].double(),
        delta_norm=float(delta.norm()),fixed_basis=True,complete_source_lift=False,
        upstream_theta_written=False))
    print(json.dumps(dict(delta_norm=float(delta.norm()),sha256=digest(a.output))),flush=True)
if __name__=="__main__":main()
