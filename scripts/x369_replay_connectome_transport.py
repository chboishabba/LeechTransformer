"""Independent original MaleCNS witness replay in native LILA recipient.
No training or source checkpoint substitution. GPU default. One packet per
invocation; run under the existing local 90s stage/checkpoint discipline.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from models.x369_connectome_recurrent import ConnectomeRecurrent


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
    return h.hexdigest()


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--packet",required=True);p.add_argument("--packet-sha",required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--group",choices=("c3","c3xc3"),default="c3xc3")
    p.add_argument("--atol",type=float,default=1e-5)
    p.add_argument("--rtol",type=float,default=1e-5)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if not 0<=a.atol<1 or not 0<=a.rtol<1:raise ValueError("parity tolerance")
    if sha(a.packet)!=a.packet_sha:raise ValueError("packet bytes")
    p=torch.load(a.packet,map_location="cpu",weights_only=True)
    if p["schema"]!="dashi.cns.lila.transport.v1" or p["biological_equivalence"] is not False:
        raise ValueError("source schema")
    ident=p["identity"];n=p["ports"].shape[1]
    if not 1<=ident["readout_steps"]<=ident["steps"]:raise ValueError("source readout policy")
    if p["order"].dtype!=torch.long or not torch.equal(p["order"].sort().values,torch.arange(n)):
        raise ValueError("node chart")
    t=time.monotonic()
    m=ConnectomeRecurrent(*(p[k].to(a.device) for k in ("rows","cols","weights","ports")),
        source_identity=dict(packet_sha=a.packet_sha,source=ident,chart=p["chart"]),
        alpha=ident["alpha"],group=a.group)
    dtype=torch.int32 if m.gen.dtype==torch.float32 else torch.int64
    if not torch.equal(m.weights().cpu().view(dtype),p["weights"].view(dtype)):
        raise ValueError("source word reopening")
    print(json.dumps(dict(stage="compiled",seconds=time.monotonic()-t,
                         generators=m.gen.numel(),private=m.res.numel())),flush=True)
    drive=p["drive"].to(a.device);z=m.reset(drive.shape[1]);out=None
    for i in range(ident["steps"]):
        z,logits=m.step(z,drive)
        if i>=ident["steps"]-ident["readout_steps"]:
            out=logits if out is None else out+logits
        elapsed=time.monotonic()-t
        print(json.dumps(dict(stage="replay",step=i+1,total=ident["steps"],
            rate=(i+1)/max(elapsed,1e-9),eta=elapsed*(ident["steps"]-i-1)/(i+1))),flush=True)
    logits=(out/ident["readout_steps"]).T.cpu();z=z.cpu()
    source=p["source_logits"];s=p["source_state"]
    state_pass=bool(torch.allclose(z,s,atol=a.atol,rtol=a.rtol))
    logit_pass=bool(torch.allclose(logits,source,atol=a.atol,rtol=a.rtol))
    action_pass=bool(torch.equal(logits.argmax(-1),source.argmax(-1)))
    receipt=dict(schema="dashi.cns.lila.replay.v1",packet_sha=a.packet_sha,source=ident,
        split=p["split"],index=p["index"],group=a.group,atol=a.atol,rtol=a.rtol,
        source_words_exact=True,state_max_error=float((z-s).abs().max()),
        logit_max_error=float((logits-source).abs().max()),state_pass=state_pass,
        logit_pass=logit_pass,argmax_pass=action_pass,seconds=time.monotonic()-t,
        maze_acceptance=False,biological_equivalence=False)
    with Path(a.output).open("x") as f:json.dump(receipt,f,allow_nan=False,indent=2)
    print(json.dumps(receipt),flush=True)
    if not (state_pass and logit_pass and action_pass):raise SystemExit(1)

if __name__=="__main__":main()
