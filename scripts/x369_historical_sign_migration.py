"""Historical recovery boundary, NOT native model execution or optimisation.

Original Leech-LILA: Anatolii Kornienko; DASHI extension.
Read the registered geometry-training summary and local checkpoint payloads.
Delegate sign/zero coercion to dashiCORE's Rust x369_sign_zero binary.
Never load pickle with weights_only=False; never alter the historical source.
A packed parameter archive is a candidate initialization, not an executable
F/T program or a historical task parity receipt.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import torch

ROOT = Path(__file__).resolve().parents[1]
def sha(data):
    return hashlib.sha256(data).hexdigest()
def file_sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def inventory(root, summary):
    rows=[]
    for arm in summary["arms"]:
        ident=arm["identity"]
        name=ident["arm"]; seed=ident["seed"]
        if name not in ("fresh","warm","historical") or type(seed) is not int:
            raise ValueError("unexpected historical arm")
        for r in arm["trajectory"]:
            step=r["step"]
            if type(step) is not int or step<0:raise ValueError("historical step")
            p=root/f"{name}_{seed}"/f"step_{step:08d}.pt"
            digest=r["checkpoint_sha256"]
            status="missing"
            if p.is_file():
                status="verified_bytes" if file_sha(p)==digest else "digest_mismatch"
            rows.append(dict(arm=name,seed=seed,step=step,path=str(p),
                checkpoint_sha256=digest,status=status,identity=ident))
    return rows

def export(row, selection, native, out):
    """Explicit parameter selection, derived from original named_parameters.
    Floating buffers and other state are not implicitly promoted to weights.
    Unsupported formats or nonfinite selected data refuse the complete export.
    """
    if row["status"]!="verified_bytes":raise ValueError("historical payload unavailable")
    data=Path(row["path"]).read_bytes()
    if sha(data)!=row["checkpoint_sha256"]:raise ValueError("historical payload changed")
    q=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
    if (q.get("schema")!=1 or q.get("kind")!="x369_geometry_training_snapshot"
        or q.get("identity")!=row["identity"] or q.get("step")!=row["step"]):
        raise ValueError("historical snapshot identity")
    state=q["model"]
    if not isinstance(selection,list) or not selection or any(type(k) is not str for k in selection) or len(set(selection))!=len(selection):
        raise ValueError("explicit unique original parameter names required")
    if not isinstance(state,dict) or any(k not in state for k in selection):
        raise ValueError("unknown original parameter")
    if sys.byteorder!="little":raise ValueError("explicit little-endian source boundary required")
    native_sha=file_sha(native); pending=[]
    for k in selection:
        t=state[k]
        if not isinstance(t,torch.Tensor) or t.layout!=torch.strided or t.dtype not in (torch.float32,torch.float64) or not t.numel():
            raise ValueError("unsupported selected parameter: "+k)
        t=t.detach().cpu().contiguous().reshape(-1)
        fmt="binary32" if t.dtype==torch.float32 else "binary64"
        shards=[]
        for start in range(0,t.numel(),1<<20):
            chunk=t[start:start+(1<<20)]
            raw=chunk.view(torch.uint8).numpy().tobytes()
            result=subprocess.run([str(native),fmt,str(chunk.numel())],input=raw,capture_output=True,timeout=80,check=True).stdout
            if len(result)!=8*((chunk.numel()+31)//32):raise ValueError("native shard length")
            # Validate transport closure, not numerical correctness of the
            # Rust converter (the separate native regression tests do that).
            for i in range(0,len(result),8):
                support=int.from_bytes(result[i:i+4],"little")
                positive=int.from_bytes(result[i+4:i+8],"little")
                valid=(1<<min(32,chunk.numel()-4*i))-1
                if support&~valid or positive&~support:raise ValueError("noncanonical packed shard")
            shards.append((start,chunk.numel(),sha(raw),result))
        pending.append((k,list(state[k].shape),fmt,shards))
    if file_sha(native)!=native_sha or file_sha(Path(row["path"]))!=row["checkpoint_sha256"]:
        raise ValueError("source/native changed during export")
    # Publication is exclusive. A missing final manifest is an incomplete
    # export, not a valid archive. Raw source and optimizer are never written.
    out.mkdir(parents=True,exist_ok=False); tensors=[]
    for i,(name,shape,fmt,shards) in enumerate(pending):
        parts=[]
        for j,(start,n,src,packed) in enumerate(shards):
            path=f"tensor_{i:06d}_{j:06d}.bin"
            with (out/path).open("xb") as f:
                f.write(packed);f.flush();os.fsync(f.fileno())
            parts.append(dict(path=path,start=start,count=n,source_raw_sha256=src,packed_sha256=sha(packed)))
        tensors.append(dict(name=name,shape=shape,source_format=fmt,shards=parts))
    manifest=dict(schema="x369.historical.sign_zero.v1",source=row,native_binary_sha256=native_sha,
        tensors=tensors,unselected_state_keys=sorted(set(state)-set(selection)),
        primitive_values=[-1,0,1],signed_zero_collapsed=True,
        source_behavior_verified=False,complete_model_compiled=False,
        update_stagnation_verified=False,release_admitted=False)
    with (out/"manifest.json").open("x",encoding="utf8") as f:
        json.dump(manifest,f,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--summary",type=Path,default=ROOT/"docs/receipts/x369_geometry_training_summary_20261127.json")
    p.add_argument("--summary-sha256",required=True)
    p.add_argument("--arm");p.add_argument("--seed",type=int);p.add_argument("--step",type=int)
    p.add_argument("--parameter-names",type=Path);p.add_argument("--native",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args()
    raw=a.summary.read_bytes()
    if sha(raw)!=a.summary_sha256:raise ValueError("historical summary SHA mismatch")
    rows=inventory(a.root,json.loads(raw))
    if a.output is None:
        print(json.dumps(dict(summary_sha256=a.summary_sha256,rows=rows),indent=2));return
    if None in (a.arm,a.seed,a.step,a.parameter_names,a.native):p.error("export needs exact arm/seed/step, parameter names and Rust binary")
    matches=[r for r in rows if (r["arm"],r["seed"],r["step"])==(a.arm,a.seed,a.step)]
    if len(matches)!=1:raise ValueError("unregistered historical checkpoint")
    export(matches[0],json.loads(a.parameter_names.read_text()),a.native.resolve(),a.output)
if __name__=="__main__":main()
