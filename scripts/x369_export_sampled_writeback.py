"""Export actual learned sampled-row deltas, not omitted cold tiles.
Fixed POD/DEIM basis writeback target only; no claim of full learned core
equivalence. M and the compiled ports must remain unchanged.
"""
import argparse,json,copy
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save
from scripts.x369_reverse_campaign import restore,SCHEMA
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import from_wave

@torch.no_grad()
def snapshot(core):
    I=torch.eye(core.n,device=core.B.device,dtype=core.B.dtype)
    return dict(M=core.M(I).detach().clone(),C=core.C(I).detach().clone(),
                ports={k:None if getattr(core,k) is None else getattr(core,k).detach().clone()
                       for k in ("B","ports","H","D","P")})


@torch.no_grad()
def sampled_delta(x,y,orig):
    for k in x["ports"]:
        a,b=x["ports"][k],y["ports"][k]
        if (a is None)!=(b is None) or (a is not None and not torch.equal(a,b)):
            raise ValueError("non-source compiled port change")
    if not torch.equal(x["M"],y["M"]):raise ValueError("M not writable in fixed basis")
    dc=y["C"]-x["C"]
    delta=from_wave(from_wave(dc).T).T.double().cpu()
    if delta.shape!=orig["C"].shape or "D" not in orig:raise ValueError("sample and sensor rows")
    target=orig["C"].double()+delta
    if not bool(torch.isfinite(target).all()):raise ValueError("finite target")
    return target,delta


def fixed_core_state(core):
    return {k:(v.detach().clone() if isinstance(v,torch.Tensor) else copy.deepcopy(v))
            for k,v in core.state_dict().items() if k!="C.values"}


def require_fixed_core(old,core):
    now=core.state_dict()
    if set(old)!=set(now)-{"C.values"}:raise ValueError("fixed core layout")
    for k,v in old.items():
        q=now[k]
        if isinstance(v,torch.Tensor):
            equal=(isinstance(q,torch.Tensor) and v.shape==q.shape and v.dtype==q.dtype and
                   torch.equal(v.contiguous().reshape(-1).view(torch.uint8),
                               q.contiguous().reshape(-1).view(torch.uint8)))
        else:equal=v==q
        if not equal:raise ValueError("fixed core word changed: "+k)


@torch.no_grad()
def resident_target(s,base):
    from scripts.x369_audit_resident_maze_chain import audit
    from scripts.x369_resident_maze_campaign import initialize_control,restore as reopen
    from scripts.x369_run_connectome_maze import open_maze_model
    from scripts.x369_source_acceptance import model_digest
    mp=pinned(base,s["resident_manifest"]);m=json.loads(mp.read_bytes())
    if (m["schema"]!="x369.connectome-maze.v1" or m["carrier"]!="compact" or
            m.get("core_scope")!="sampled_C_only" or m.get("initialization_control","source")!="source" or
            m.get("require_port_anchor") is not True):
        raise ValueError("registered original sampled-C-only resident carrier")
    directory=(base/s["directory"]).resolve()
    ledger=audit(mp,s["resident_manifest"]["sha256"],directory)
    cp_path=pinned(base,s["learned"])
    if (not ledger["complete"] or not ledger["clean"] or ledger["latest_sha"]!=s["learned"]["sha256"] or
            cp_path.resolve()!=(directory/f"episode_{len(m['train_schedule']):06d}.pt").resolve()):
        raise ValueError("complete original resident checkpoint chain")
    chart=torch.load(pinned(base,s["chart"]),map_location="cpu",weights_only=True,mmap=True)
    hot=torch.load(pinned(mp.parent,m["hot"]),map_location="cpu",weights_only=True,mmap=True)
    if (hot["schema"]!="cns.compact.hot.v1" or chart["schema"]!="cns.compact.embodied.v1" or
            hot["source_sha"]!=chart["source_sha"] or hot["basis_sha"]!=chart["basis_sha"] or
            hot["ports"]!=chart["ports"] or hot["source_sha"]!=m["connectome"]["sha256"]):
        raise ValueError("same original fixed-basis chart")
    assert_gpu()
    net=open_maze_model(m,mp.parent);initialize_control(net,m)
    if {k for k,p in net.core.named_parameters() if p.requires_grad}!={"C.values"}:
        raise ValueError("only sampled C core words writable")
    old=fixed_core_state(net.core);x=snapshot(net.core)
    cp=torch.load(cp_path,map_location="cpu",weights_only=True,mmap=True)
    if "language_retention" in m and model_digest(net.backbone)!=cp["initial_backbone_sha256"]:
        raise ValueError("resident initialization digest")
    reopen(net,cp["delta"]);require_fixed_core(old,net.core)
    if "language_retention" in m and model_digest(net.backbone)!=cp["backbone_sha256"]:
        raise ValueError("resident learned backbone digest")
    target,delta=sampled_delta(x,snapshot(net.core),chart["chart"])
    pinned(base,s["resident_manifest"]);pinned(base,s["learned"]);pinned(base,s["chart"])
    pinned(mp.parent,m["hot"])
    return dict(schema="malecns.sampled-writeback-target.v1",
        source_sha=chart["source_sha"],basis_sha=chart["basis_sha"],ports=chart["ports"],
        ports_sha=chart["ports_sha"],chart_sha=s["chart"]["sha256"],
        initial_hot_sha=m["hot"]["sha256"],learned_sha=s["learned"]["sha256"],
        resident_manifest_sha=s["resident_manifest"]["sha256"],C=target,D=chart["chart"]["D"].double(),
        delta_norm=float(delta.norm()),fixed_basis=True,complete_source_lift=False,
        upstream_theta_written=False,other_learned_ports_written=False)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]=="x369.resident-source-writeback-target.v1":
        result=resident_target(s,base)
        if digest(a.manifest)!=a.manifest_sha:raise ValueError("changed manifest")
        atomic_save(a.output,result)
        print(json.dumps(dict(delta_norm=result["delta_norm"],sha256=digest(a.output))),flush=True)
        return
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
    orig=chart["chart"]
    target,delta=sampled_delta(snapshot(x),snapshot(y),orig)
    atomic_save(a.output,dict(schema="malecns.sampled-writeback-target.v1",
        source_sha=chart["source_sha"],basis_sha=chart["basis_sha"],ports=chart["ports"],
        ports_sha=chart["ports_sha"],chart_sha=s["chart"]["sha256"],
        initial_sha=s["initial"]["sha256"],learned_sha=s["learned"]["sha256"],
        reverse_manifest_sha=s["reverse_manifest"]["sha256"],C=target,D=orig["D"].double(),
        delta_norm=float(delta.norm()),fixed_basis=True,complete_source_lift=False,
        upstream_theta_written=False))
    print(json.dumps(dict(delta_norm=float(delta.norm()),sha256=digest(a.output))),flush=True)
if __name__=="__main__":main()
