"""Cumulative, host-only native LILA training campaign.

Reuse the admitted corpus runner; each native invocation has a <=90s
timeout and exclusive checkpoint publication. Development evaluation
does not consume the training-time budget or select a checkpoint.
No GPU, recovery override, holdout tuning, automatic failure retry,
or new model owner. Original Leech-LILA: Anatolii Kornienko.
"""
import argparse
import math
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.x369_native_corpus_run import admitted,invoke,publish,verified,digest
from scripts.x369_corpus_admission import require,strict_json

def campaign(a):
    require(a.minutes and all(math.isfinite(m) and 0<m<=60 for m in a.minutes)
        and all(x<y for x,y in zip(a.minutes,a.minutes[1:])),
        "strictly increasing cumulative minutes, at most 60")
    require(1<=a.chunk_windows<=4096 and 0<a.chunk_seconds<=90,"campaign chunk budget")
    base,_,_,_=admitted(a)
    total=base["splits"]["train"]["windows"]
    out=a.output.resolve();out.mkdir(mode=0o700,parents=True,exist_ok=False)
    args=vars(a).copy()
    checkpoint=a.checkpoint.resolve(strict=True) if a.checkpoint else None
    checkpoint_sha=a.checkpoint_sha256
    cursor=0
    if checkpoint:
        require(checkpoint_sha and digest(checkpoint)==checkpoint_sha,"initial checkpoint identity")
        name=checkpoint.name
        require(name.startswith("credit_") and name.endswith(".x369"),"checkpoint name")
        cursor=int(name[7:-5]);require(0<cursor<=total,"initial checkpoint cursor")
    elapsed=0.0;sequence=0;rate=None;milestones=[]
    for minutes in a.minutes:
        target=minutes*60
        while elapsed<target and cursor<total:
            remaining=target-elapsed
            # Adapt conservatively to observed end-to-end training speed.
            # No synthetic throughput estimate is recorded as a result.
            seconds=min(a.chunk_seconds,remaining)
            if seconds<0.05:break
            windows=min(a.chunk_windows,total-cursor)
            if rate is not None:windows=min(windows,max(1,int(rate*seconds*0.7)))
            path=out/f"train_{sequence:05d}";sequence+=1
            ns=SimpleNamespace(**dict(args,command="train",output=path,
                max_new=windows,timeout_seconds=seconds,checkpoint=checkpoint,
                checkpoint_sha256=checkpoint_sha))
            before=monotonic()
            try:invoke(ns)
            except SystemExit as exc:
                if exc.code!=2:raise
            duration=monotonic()-before;elapsed+=duration
            r=strict_json((path/"receipt.json").read_bytes())
            require(r["status"] in ("PASS","TIMEOUT") and r["gpu_executed"] is False,
                "native training failed; inspect invocation before continuing")
            require(not r["unreported_checkpoints"],"unreported checkpoint; independent inspection required")
            completed=r["reported_checkpoints"]
            require(bool(completed),"no complete training window; stop rather than retry")
            last=completed[-1];new_cursor=last["windows"]
            require(new_cursor>cursor and new_cursor<=total,"nonprogressing training cursor")
            checkpoint=(path/last["path"]).resolve(strict=True);checkpoint_sha=last["sha256"]
            require(checkpoint.is_relative_to(path) and digest(checkpoint)==checkpoint_sha,
                "reported checkpoint identity")
            rate=(new_cursor-cursor)/duration;cursor=new_cursor
        require(checkpoint is not None,"no trained checkpoint for development evaluation")
        eval_path=out/f"development_{len(milestones):02d}"
        invoke(SimpleNamespace(**dict(args,command="evaluate",output=eval_path,
            split="development",checkpoint=checkpoint,checkpoint_sha256=checkpoint_sha,
            timeout_seconds=90.0)))
        metrics=strict_json((eval_path/"stdout.jsonl").read_bytes().splitlines()[0])
        result=dict(requested_training_seconds=target,observed_training_wall_seconds=elapsed,
            completed_windows=cursor,checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_sha,
            training_stream_exhausted=cursor==total,development=metrics,
            native_last_chunk_windows_per_second=rate)
        milestones.append(result);publish(out/f"milestone_{len(milestones):02d}.json",result)
        if cursor==total:break
    publish(out/"campaign.json",dict(schema="x369.native-campaign.v1",
        architecture=base["architecture"],training_identity=base["training_identity"],
        requested_minutes=a.minutes,observed_training_wall_seconds=elapsed,
        milestones=milestones,gpu_executed=False,heldout_used_for_training=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("core","preflight","prepared","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("core-head","preflight-sha256","prepared-sha256"):p.add_argument("--"+k,required=True)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--checkpoint-sha256")
    p.add_argument("--minutes",type=float,nargs="+",default=[2,5,10])
    p.add_argument("--chunk-windows",type=int,default=256)
    p.add_argument("--chunk-seconds",type=float,default=60)
    for k,v in (("cells",2000000),("work",100000000),("scope",16)):
        p.add_argument("--"+k,type=int,default=v)
    campaign(p.parse_args())
if __name__=="__main__":main()
