"""Assemble separately acquired physical words into one immutable bank.
Evaluator paths and poses remain outside the training word. Same sensor,
clock and physical chart for all episodes. No relabeling or split changes.
"""
import argparse,json,math,time
from pathlib import Path
from scripts.x369_plato_local import digest,pinned
from scripts.x369_flybody_b0 import publish

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True);p.add_argument("--manifest-sha",required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    if digest(a.manifest)!=a.manifest_sha:raise ValueError("manifest identity")
    s=json.loads(a.manifest.read_bytes());base=a.manifest.parent
    if s["schema"]!="x369.physical-bank.v1" or not s["episodes"]:raise ValueError("bank contract")
    bank=[];ids=set();families={};layouts={};total=0
    for q in s["episodes"]:
        w=json.loads(pinned(base,q["word"]).read_bytes());r=json.loads(pinned(base,q["metrics"]).read_bytes())
        if len(w)!=1:raise ValueError("single physical acquisition")
        e=w[0];rows=e["records"];sp=e["split"]
        if (e["id"] in ids or sp not in ("train","dev","heldout")
                or r["episode"]!=e["id"] or r["split"]!=sp or r["steps"]!=len(rows)
                or r["physical_chart_sha"]!=s["physical_chart_sha"]
                or r["sensor_names"]!=s["sensor_names"] or r["policy"]!=q["policy"]
                or r["manifest_sha"]!=q["rollout_manifest_sha"] or not 0<len(rows)<=256):
            raise ValueError("physical receipt identity")
        ids.add(e["id"])
        for ledger,k in ((families,e["family"]),(layouts,r["layout"])):
            if ledger.setdefault(k,sp)!=sp:raise ValueError("cross-split layout/family")
        for i,v in enumerate(rows):
            if (v["episode_id"]!=e["id"] or v["split"]!=sp or v["step"]!=i
                    or v["phase"]!="post_observation_pre_action"
                    or v["tick_seconds"]!=r["physical_chart"]["tick_seconds"]
                    or v["next_tick"]-v["tick"]!=r["physical_chart"]["substeps"]
                    or (i and (rows[i-1]["terminal"] or rows[i-1]["next_tick"]!=v["tick"]
                         or rows[i-1]["next_observation"]!=v["observation"]))):
                raise ValueError("contiguous physical word")
            if any(len(v[k])!=n or any(not math.isfinite(x) or abs(x)>1 for x in v[k])
                   for k,n in (("observation",len(s["sensor_names"])),("next_observation",len(s["sensor_names"])),("command",2))):
                raise ValueError("bounded local sensor and command")
        if rows[-1]["terminal"] is not True:raise ValueError("complete physical word")
        bank.append(dict(e,layout=r["layout"],physical_chart_sha=r["physical_chart_sha"]));total+=len(rows)
        if total>4096:raise ValueError("bounded bank, shard campaigns")
    publish(a.output,bank)
    print(json.dumps(dict(episodes=len(bank),steps=total,sha256=digest(a.output))),flush=True)
if __name__=="__main__":main()
