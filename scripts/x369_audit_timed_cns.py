"""Pinned episode join and lag audit; same clock, no time alignment by similarity.
Continuous targets come from actual compact teacher capture. Spike events
must come from an independent attributed simulator/recording producer.
Neither source is fabricated by thresholding LILA/CNS activations.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from scripts.x369_plato_local import pinned,digest
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_cns_temporal_alignment import spike_features,audit
from scripts.x369_flybody_b0 import publish

def join(base,s,device):
    episodes=[]
    field=s.get("learner_field","learner_state")
    if field not in ("learner_state","learner_hidden"):raise ValueError("explicit learner boundary")
    if s["signal_kind"] not in ("continuous_model","simulated_spikes","recorded_spikes"):
        raise ValueError("declared source signal")
    for spec in s["episodes"]:
        bank=json.loads(pinned(base,spec["word"]).read_bytes())
        matches=[e for e in bank if e["id"]==spec["episode_id"]]
        if len(matches)!=1:raise ValueError("unique timed episode")
        e=matches[0];r=e["records"]
        if len(r)<3 or any(v["step"]!=i or v["episode_id"]!=e["id"] or v["split"]!=e["split"]
                or v["phase"]!="post_observation_pre_action"
                or v["learner_revision"]!=s["lila_revision"]
                or v["tick_seconds"]!=s["tick_seconds"]
                or type(v["tick"])is not int or type(v["next_tick"])is not int
                or v["tick"]>=v["next_tick"]
                or (i and (r[i-1]["terminal"] or r[i-1]["next_tick"]!=v["tick"]
                       or r[i-1]["next_observation"]!=v["observation"])) for i,v in enumerate(r)):
            raise ValueError("causal body decision boundary")
        ticks=[v["tick"] for v in r]
        q=torch.load(pinned(base,spec["neural"]),map_location="cpu",weights_only=True,mmap=True)
        if (q["episode_id"]!=e["id"] or q["word_sha"]!=spec["word"]["sha256"]
                or q["signal_kind"]!=s["signal_kind"] or q["cns_revision"]!=s["cns_revision"]
                or q["port_revision"]!=s["port_revision"] or q["clock_revision"]!=s["clock_revision"]
                or q["tick_seconds"]!=s["tick_seconds"]):
            raise ValueError("same neural source and timed word")
        if s["signal_kind"]=="continuous_model":
            if q["schema"]!="x369.timed-cns-state.v1" or q["ticks"]!=ticks:raise ValueError("continuous boundaries")
            c=q["states"]
        else:
            if q["schema"]!="x369.timed-cns-spikes.v1" or not q.get("event_provenance"):
                raise ValueError("explicit event producer")
            pop=torch.load(pinned(base,s["population"]),map_location="cpu",weights_only=True)
            if q["population_sha"]!=s["population"]["sha256"]:raise ValueError("neuron order and population")
            c=spike_features(q["ticks"].to(device),q["neurons"].to(device),
                torch.tensor(ticks,dtype=torch.long,device=device),pop.to(device),
                start=q["start"],tick_seconds=s["tick_seconds"],taus=s["taus"]).cpu()
        episodes.append(dict(id=e["id"],family=e["family"],split=e["split"],ticks=ticks,cns=c,
            lila=[v[field] for v in r],observation=[v["observation"] for v in r],
            command=[v["command"] for v in r],consequence=[v["next_observation"] for v in r],
            **{k:s[k] for k in ("cns_revision","lila_revision","port_revision","signal_kind","clock_revision")}))
    return episodes

def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--manifest-sha",required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda");a=p.parse_args();start=time.monotonic()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes())
    if s["schema"]!="x369.temporal-alignment.v1" or not math.isfinite(s["tick_seconds"]) or s["tick_seconds"]<=0:
        raise ValueError("declared clock")
    if torch.device(a.device).type=="cuda":assert_gpu()
    if s["evaluate"]=="heldout":
        dev=json.loads(pinned(a.manifest.parent,s["dev_selection"]).read_bytes())
        frozen={k:s[k] for k in ("signal_kind","cns_revision","lila_revision","port_revision","clock_revision","tick_seconds","rank","lag","ridge","common_start")}
        frozen["learner_field"]=s.get("learner_field","learner_state")
        frozen["taus"]=s.get("taus")
        frozen["population"]=s.get("population")
        if dev["schema"]!="x369.temporal-alignment.receipt.v1" or dev["split"]!="dev" or dev["configuration"]!=frozen:
            raise ValueError("heldout requires pinned dev-selected configuration")
    rows=join(a.manifest.parent,s,a.device)
    train_ids={e["id"] for e in rows if e["split"]=="train"}
    train_binding=sorted([(q["episode_id"],q["word"]["sha256"],q["neural"]["sha256"]) for q in s["episodes"] if q["episode_id"] in train_ids])
    if s["evaluate"]=="heldout" and dev["train_binding"]!=[list(q) for q in train_binding]:
        raise ValueError("heldout must reuse exact dev-fit training bytes")
    result=audit(rows,lag=s["lag"],rank=s["rank"],ridge=s["ridge"],device=a.device,evaluate=s["evaluate"],common_start=s["common_start"])
    config={k:s[k] for k in ("signal_kind","cns_revision","lila_revision","port_revision","clock_revision","tick_seconds","rank","lag","ridge","common_start")}
    config.update(learner_field=s.get("learner_field","learner_state"),taus=s.get("taus"),population=s.get("population"))
    result.update(configuration=config,train_binding=train_binding,schema="x369.temporal-alignment.receipt.v1",manifest_sha=a.manifest_sha,
        lag_seconds=s["lag"]*result["decision_ticks"]*s["tick_seconds"],learner_field=s.get("learner_field","learner_state"),
        seconds=time.monotonic()-start)
    publish(a.output,result);print(json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__":main()
