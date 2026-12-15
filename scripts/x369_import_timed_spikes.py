"""Import externally simulated/recorded spike events into the same timed audit.
No firing-rate or threshold-derived pseudo-spikes. Require a separately
attributed clock-synchronization receipt and source neuron order. This
validates byte identity and integer clock support, not biological truth.
CSV columns tick,neuron_id; tick already in the declared common clock.
"""
import argparse,csv,json,math
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest,atomic_save

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if (s["schema"]!="x369.spike-import.v1" or s["signal_kind"] not in ("simulated_spikes","recorded_spikes")
            or not all(s[k] for k in ("cns_revision","port_revision","clock_revision","event_provenance"))
            or not math.isfinite(s["tick_seconds"]) or s["tick_seconds"]<=0
            or type(s["start"])is not int or not 1<=s["max_events"]<=2_000_000):
        raise ValueError("attributed spike source")
    # Receipt is evidence supplied by external producer; not inferred
    # from correlation or automatically certified by hashing its bytes.
    pinned(base,s["clock_receipt"])
    order=json.loads(pinned(base,s["neuron_order"]).read_bytes())
    if (not isinstance(order,list) or not order or len(order)>1_000_000
            or any(not isinstance(i,str) or not i for i in order) or len(set(order))!=len(order)):
        raise ValueError("explicit ordered source neuron IDs")
    pop=torch.load(pinned(base,s["population"]),map_location="cpu",weights_only=True)
    if pop.dtype!=torch.long or pop.shape!=(len(order),):raise ValueError("population layout")
    bank=json.loads(pinned(base,s["word"]).read_bytes())
    e=[e for e in bank if e["id"]==s["episode_id"]]
    if len(e)!=1 or not e[0]["records"]:raise ValueError("unique timed word")
    r=e[0]["records"];last=r[-1]["tick"]
    if (type(last)is not int or type(r[0]["tick"])is not int or s["start"]>r[0]["tick"]
            or any(v["tick_seconds"]!=s["tick_seconds"] or v["phase"]!="post_observation_pre_action" for v in r)):
        raise ValueError("same physical clock")
    lookup={i:j for j,i in enumerate(order)};ticks=[];neurons=[]
    with pinned(base,s["events"]).open(newline="") as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=["tick","neuron_id"]:raise ValueError("integer timed event CSV")
        for row in reader:
            t=int(row["tick"])
            if (len(ticks)>=s["max_events"] or t<s["start"] or t>=last
                    or (ticks and t<ticks[-1]) or row["neuron_id"] not in lookup):
                raise ValueError("event support/order/budget")
            ticks.append(t);neurons.append(lookup[row["neuron_id"]])
    atomic_save(a.output,dict(schema="x369.timed-cns-spikes.v1",signal_kind=s["signal_kind"],
        episode_id=s["episode_id"],word_sha=s["word"]["sha256"],cns_revision=s["cns_revision"],
        port_revision=s["port_revision"],clock_revision=s["clock_revision"],tick_seconds=s["tick_seconds"],
        event_provenance=s["event_provenance"],event_sha=s["events"]["sha256"],
        neuron_order_sha=s["neuron_order"]["sha256"],population_sha=s["population"]["sha256"],
        clock_receipt_sha=s["clock_receipt"]["sha256"],start=s["start"],
        ticks=torch.tensor(ticks,dtype=torch.long),neurons=torch.tensor(neurons,dtype=torch.long),
        biological_event_identity_certified=False))
if __name__=="__main__":main()
