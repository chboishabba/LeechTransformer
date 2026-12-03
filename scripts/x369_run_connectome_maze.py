"""One bounded native maze episode per invocation; immutable checkpoint chain.
Original source packet and native LILA checkpoint are independently pinned.
No synthetic source fallback, no external solver during policy selection.
"""
import argparse
import json
import math
import time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,open_source,atomic_save,digest
from scripts.x369_p0_active import mode_contract,initialise
from scripts.x369_egocentric_maze import Maze,validate_splits
from models.x369_connectome_recurrent import ConnectomeRecurrent
from models.x369_reduced_connectome import ReducedConnectome
from models.x369_embodied_lila import EmbodiedLila,ARMS,collect,train_episode


def open_maze_model(s,base):
    torch.manual_seed(s["seed"])
    model,_,_,encode,_,_,_=open_source(s["lila"],base)
    model,_=initialise(model,dict(initialization="warm",seed=s["seed"],lambda_geo=model.cfg.lambda_geo,
        mode=s["lila"]["mode"],train_scope=s.get("backbone_scope","all_active")))
    if s.get("backbone_scope")=="frozen":
        model.requires_grad_(False)
    if s.get("carrier","full_reference")=="compact":
        # Only the hot packet and calibration receipts are opened here.
        # The original graph, full basis and cold tiles remain off-device.
        h=torch.load(pinned(base,s["hot"]),map_location="cpu",weights_only=True,mmap=True)
        if (h["schema"]!="cns.compact.hot.v1" or h["source_sha"]!=s["connectome"]["sha256"]
                or "D" not in h or "P" not in h
                or h["ports"]!={k:s[k] for k in ("sensors","motors","readback")}):
            raise ValueError("compact source and ports")
        if s.get("require_port_anchor",False) and (not h.get("anchors_sha") or h.get("anchor_rank",0)<1
                or h.get("nonlinear_field")!="unforced"):
            raise ValueError("production chart requires anchored unforced snapshot fit")
        admission=s["compact_admission"]
        limits=admission["limits"]
        names=("state_max_error","motor_max_error","readback_max_error")
        if (any(not math.isfinite(limits[k]) or limits[k]<0 for k in names)
                or not 0<limits["min_action_agreement"]<=1
                or type(limits["min_steps"]) is not int or limits["min_steps"]<1):
            raise ValueError("declared calibration limits")
        seen=set();steps=0;agree=0
        for spec in admission["receipts"]:
            v=json.loads(pinned(base,spec).read_bytes())
            if (v["schema"]!="cns.compact.replay.v1" or v["source_sha"]!=h["source_sha"]
                    or v["basis_sha"]!=h["basis_sha"] or v["hot_sha"]!=s["hot"]["sha256"]
                    or v["split"]!="dev" or v["trace_sha"] in seen or not v["records"]):
                raise ValueError("independent dev replay binding")
            seen.add(v["trace_sha"])
            for r in v["records"]:
                if any(not math.isfinite(r[k]) or not 0<=r[k]<=limits[k] for k in names):
                    raise ValueError("compact calibration error gate")
                steps+=1;agree+=int(r["action_agreement"] is True)
        if steps<limits["min_steps"] or agree/steps<limits["min_action_agreement"]:
            raise ValueError("compact calibration coverage")
        device=model.tok_emb.weight.device
        tiles={k:{key:v.to(device) if isinstance(v,torch.Tensor) else v for key,v in t.items()}
               for k,t in h["tiles"].items()}
        core=ReducedConnectome(tiles["M"],tiles["C"],*(h[k].to(device) for k in ("B","R","H")),
            alpha=h["source"]["alpha"],source_identity=s["hot"]["sha256"],
            **{k:h[k].to(device) for k in ("D","P") if k in h})
        net=EmbodiedLila(model,core,s["sensors"],s["readback"],encode,
            mode_kwargs=mode_contract(model,s["lila"]["mode"])["forward_kwargs"])
        del h,tiles
    elif s.get("carrier","full_reference")=="full_reference":
        packet=torch.load(pinned(base,s["connectome"]),map_location="cpu",weights_only=True)
        if packet["schema"]!="dashi.cns.lila.transport.v1":raise ValueError("source schema")
        parity=json.loads(pinned(base,s["source_parity"]).read_bytes())
        if (parity.get("schema")!="dashi.cns.lila.replay.v1" or parity.get("packet_sha")!=s["connectome"]["sha256"]
                or parity.get("source")!=packet["identity"] or parity.get("group")!=s["group"]
                or any(parity.get(k) is not True for k in ("source_words_exact","state_pass","logit_pass","argmax_pass"))
                or not 0<=parity.get("atol",1)<=1e-5 or not 0<=parity.get("rtol",1)<=1e-5):
            raise ValueError("original source replay gate")
        order=packet["order"];n=order.numel()
        if order.dtype!=torch.long or not torch.equal(order.sort().values,torch.arange(n)):
            raise ValueError("source chart")
        inv=torch.empty_like(order);inv[order]=torch.arange(n)
        def addresses(ids):
            if not ids or any(type(i)is not int or not 0<=i<n for i in ids) or len(set(ids))!=len(ids):
                raise ValueError("source addresses")
            return inv[torch.tensor(ids)].tolist()
        device=model.tok_emb.weight.device
        w=packet["weights"].to(device)
        ports=w.new_zeros((6,n))
        if len(s["motors"])!=6:raise ValueError("six motor groups")
        for i,group in enumerate(s["motors"]):
            idx=addresses(group);ports[i,idx]=1/len(idx)
        # Exact source weight dtype must agree with LILA; no silent casting.
        core=ConnectomeRecurrent(packet["rows"].to(device),packet["cols"].to(device),w,ports,
              source_identity=dict(packet_sha=s["connectome"]["sha256"],identity=packet["identity"],
                                   motors=s["motors"]),alpha=packet["identity"]["alpha"],group=s["group"])
        word=torch.int32 if w.dtype==torch.float32 else torch.int64
        if not torch.equal(core.weights().view(word),w.view(word)):raise ValueError("source reopening")
        net=EmbodiedLila(model,core,addresses(s["sensors"]),addresses(s["readback"]),encode,
            mode_kwargs=mode_contract(model,s["lila"]["mode"])["forward_kwargs"])
        del packet,w
    else:
        raise ValueError("explicit carrier")
    return net

def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("init","train","evaluate"))
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--manifest-sha",required=True)
    p.add_argument("--previous",type=Path);p.add_argument("--previous-sha")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--index",type=int)
    a=p.parse_args()
    start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest bytes")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.connectome-maze.v1" or s["arm"] not in ARMS or s["lila"]["kind"]!="lila":
        raise ValueError("manifest schema")
    if not math.isfinite(s["lr"]) or s["lr"]<=0 or type(s["carry"]) is not bool:
        raise ValueError("learning policy")
    mazes=[Maze(m["family"],m["split"],tuple(m["grid"]),m.get("heading",0)) for m in s["mazes"]]
    validate_splits(mazes)
    if (a.previous is None)!=(a.previous_sha is None) or (a.action=="init")!=(a.previous is None):
        raise ValueError("checkpoint chain")
    if a.action!="init":
        if type(a.index)is not int or not 0<=a.index<len(mazes):raise ValueError("episode index")
        if a.action=="train" and mazes[a.index].split!="train":raise ValueError("train split")
        if a.action=="evaluate" and mazes[a.index].split not in ("dev","heldout"):raise ValueError("evaluation split")
    net=open_maze_model(s,base)
    print(json.dumps(dict(stage="compiled",seconds=time.monotonic()-start)),flush=True)
    optimizer=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=s["lr"])
    revision=0;history=[]
    if a.previous is not None:
        if digest(a.previous)!=a.previous_sha:raise ValueError("prior checkpoint bytes")
        prev=torch.load(a.previous,map_location="cpu",weights_only=True)
        if prev["schema"]!="x369.connectome-maze.checkpoint.v1" or prev["manifest_sha"]!=a.manifest_sha:
            raise ValueError("checkpoint manifest")
        net.load_state_dict(prev["model"],strict=True);revision=prev["revision"];history=prev["history"]
        if a.action=="train":optimizer.load_state_dict(prev["optimizer"])
        del prev
    if a.action=="evaluate":
        _,result=collect(net,mazes[a.index],max_steps=s["max_steps"],carry=s["carry"],greedy=True)
        result.update(revision=revision,checkpoint_sha=a.previous_sha,manifest_sha=a.manifest_sha,
                      index=a.index,split=mazes[a.index].split,donor_assisted=False,learning=False)
        with a.output.open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
    else:
        result=dict(initialised=True)
        if a.action=="train":
            result=train_episode(net,optimizer,mazes[a.index],max_steps=s["max_steps"],
                arm=s["arm"],seed=s["seed"]+revision,carry=s["carry"],truncation=s["truncation"])
            revision+=1;history=history+[dict(index=a.index,**result)]
        atomic_save(a.output,dict(schema="x369.connectome-maze.checkpoint.v1",
            manifest_sha=a.manifest_sha,previous_sha=a.previous_sha,revision=revision,
            model=net.state_dict(),optimizer=optimizer.state_dict(),history=history))
    print(json.dumps(dict(result,stage=a.action,revision=revision,seconds=time.monotonic()-start,
                         output_sha=digest(a.output)),allow_nan=False),flush=True)

if __name__=="__main__":main()
