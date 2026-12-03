"""Consume complete anatomical spike-source shard chain without CSV expansion.
Only the existing timed neural packet is published; source state and graph
remain offline. Boundary-equal events belong to the next interval; final
boundary events are excluded from the strict-past consumer.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save

def export(base,s):
    if s["schema"]!="x369.anatomical-spike-join.v1" or not s["shards"]:
        raise ValueError("registered shard chain")
    mp=pinned(base,s["run_manifest"]);run=json.loads(mp.read_bytes())
    if run["schema"]!="malecns.timed-spike-run.v1":raise ValueError("source run schema")
    model_path=pinned(mp.parent,run["model"]);model=json.loads(model_path.read_bytes())
    if model["schema"]!="malecns.spike-model.v1":raise ValueError("source model schema")
    if "conductance_shadow" in model and "conductance_reference" in model:raise ValueError("one physical lane")
    mode="shadow" if "conductance_shadow" in model else "reference" if "conductance_reference" in model else "current"
    graph=torch.load(pinned(model_path.parent,model["graph"]),map_location="cpu",weights_only=True,mmap=True)
    order=json.loads(pinned(base,s["neuron_order"]).read_bytes())
    if graph["schema"]!="malecns.spike-csr.v1" or graph["ids"]!=order:
        raise ValueError("same anatomical neuron order")
    n=len(order);del graph
    receipt=json.loads(pinned(base,s["population_receipt"]).read_bytes())
    if (receipt["schema"]!="malecns.spike-population.receipt.v1"
            or receipt["graph_sha"]!=model["graph"]["sha256"]
            or receipt["order_sha"]!=s["neuron_order"]["sha256"]
            or receipt["population_sha"]!=s["population"]["sha256"]):
        raise ValueError("same graph and annotation population receipt")
    pop=torch.load(pinned(base,s["population"]),map_location="cpu",weights_only=True)
    if pop.dtype!=torch.long or pop.shape!=(n,):raise ValueError("population support")
    if not all(s.get(k) for k in ("port_revision","clock_revision")):raise ValueError("clock and port identity")
    if model.get("port_revision")!=s["port_revision"] or model.get("clock_revision")!=s["clock_revision"]:
        raise ValueError("same model clock and port revision")
    bank=json.loads(pinned(mp.parent,run["word"]).read_bytes())
    ep=[e for e in bank if e["id"]==run["episode_id"]]
    if len(ep)!=1:raise ValueError("unique episode")
    r=ep[0]["records"];final=r[-1]["tick"];dt=model["lif"]["dt"]
    if r[0]["tick"]!=0 or any(v["tick_seconds"]!=dt for v in r):raise ValueError("clock identity")
    parent=None;end=0;ts=[];ns=[];events=0;work=0
    for spec in s["shards"]:
        q=torch.load(pinned(base,spec),map_location="cpu",weights_only=True,mmap=True)
        if (q["schema"]!="malecns.spike-shard.v1" or q["manifest_sha"]!=s["run_manifest"]["sha256"]
                or q["model_sha"]!=run["model"]["sha256"] or q["word_sha"]!=run["word"]["sha256"]
                or q["episode_id"]!=run["episode_id"] or q["parent_sha"]!=parent
                or q["begin"]!=end or not end<q["end"]<=final or q["final"]!=final
                or q["node_count"]!=n or q["signal_kind"]!="simulated_spikes"
                or q.get("physical_model","current")!=mode or q.get("refinement_required") is not None):
            raise ValueError("complete causal chain")
        t,j=q["ticks"],q["neurons"]
        if (t.ndim!=1 or j.shape!=t.shape or t.dtype!=torch.long or j.dtype!=torch.long
                or bool(((t<=end)|(t>q["end"])).any()) or bool((t[1:]<t[:-1]).any())
                or bool(((j<0)|(j>=n)).any())):raise ValueError("event addresses")
        if t.numel()>1 and bool(((t[1:]==t[:-1])&(j[1:]<=j[:-1])).any()):
            raise ValueError("unique ordered per-tick spikes")
        keep=t<final;ts.append(t[keep]);ns.append(j[keep]);events+=int(keep.sum())
        if events>2_000_000:raise ValueError("episode event budget; compress by bounded intervals before export")
        end=q["end"];parent=spec["sha256"];work+=q["edge_actions"]
        del q
    if end!=final:raise ValueError("unfinished source episode")
    return dict(schema="x369.timed-cns-spikes.v1",signal_kind="simulated_spikes",
        episode_id=run["episode_id"],word_sha=run["word"]["sha256"],
        cns_revision=run["model"]["sha256"],port_revision=s["port_revision"],
        clock_revision=s["clock_revision"],tick_seconds=dt,start=0,
        population_sha=s["population"]["sha256"],neuron_order_sha=s["neuron_order"]["sha256"],
        population_receipt_sha=s["population_receipt"]["sha256"],
        event_provenance="MaleCNS anatomical discrete exponential-synapse comparator; physical model="+mode+"; not measured or trained E8CNS",
        physical_model=mode,floating_point_certified=False,
        source_run_sha=s["run_manifest"]["sha256"],source_last_shard_sha=parent,
        ticks=torch.cat(ts),neurons=torch.cat(ns),edge_actions=work,
        biological_event_identity_certified=False)

def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());q=export(a.manifest.parent,s)
    atomic_save(a.output,q)
    print(json.dumps(dict(events=len(q["ticks"]),sha256=digest(a.output))),flush=True)
if __name__=="__main__":main()
