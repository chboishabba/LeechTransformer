"""Native resource referee for a pinned compact chart, not task acceptance.
Same drive word / state, FP32 resident versus packed code. Device arithmetic
only; explicit CPU reference optional. Record actual synchronization and
allocator peak separately from logical payload and archive bytes.
"""
import argparse,json,time,statistics
from pathlib import Path
import torch
from scripts.x369_plato_local import digest
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from models.x369_reduced_connectome import ReducedConnectome
from models.x369_packed_e8_action import PackedE8Action
from models.x369_dyadic_e8_tiles import decode
from models.x369_shared_tile_action import expand

def load(path,sha):
    if digest(path)!=sha:raise ValueError("pinned packet")
    return torch.load(path,map_location="cpu",weights_only=True,mmap=True)

@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("hot","trace","output"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("hot","trace"):p.add_argument("--"+k+"-sha",required=True)
    p.add_argument("--archive",type=Path);p.add_argument("--archive-sha")
    p.add_argument("--device",default="cuda")
    p.add_argument("--repeats",type=int,default=3);p.add_argument("--chunk",type=int,default=256)
    p.add_argument("--mode",choices=("float","packed"),default="float")
    a=p.parse_args()
    if not 1<=a.repeats<=10 or a.chunk<1:raise ValueError("bounded repeats")
    dev=torch.device(a.device);gpu=dev.type=="cuda"
    if gpu:assert_gpu()
    if digest(a.trace)!=a.trace_sha:raise ValueError("trace bytes")
    trace=json.loads(a.trace.read_bytes())
    if trace["split"]!="dev" or not trace["drives"]:raise ValueError("dev word only")
    h=load(a.hot,a.hot_sha)
    if h["schema"]!="cns.compact.hot.v1":raise ValueError("hot schema")
    def sync():
        if gpu:torch.cuda.synchronize(dev)
    if gpu:torch.cuda.reset_peak_memory_stats(dev)
    tiles={k:{key:v.to(dev) if isinstance(v,torch.Tensor) else v for key,v in t.items()} for k,t in h["tiles"].items()}
    core=ReducedConnectome(tiles["M"],tiles["C"],*(h[k].to(dev) for k in ("B","R","H")),
        alpha=h["source"]["alpha"],source_identity=a.hot_sha,
        **{k:h[k].to(dev) for k in ("D","P") if k in h}).eval()
    drives=[core.B.new_tensor(u).reshape(-1,1) for u in trace["drives"]]
    def run():
        z=core.reset();outputs=[]
        for u in drives:
            z,y=core.sensor_step(z,u);outputs.append(y)
        return z,torch.stack(outputs),core.read_state(z)
    # The comparison uses expanded literal tiles only offline. Do not
    # count their transient creation as resident shared execution.
    from models.x369_reduced_connectome import E8TileAction
    for k in ("M","C"):
        setattr(core,k,E8TileAction(expand(tiles[k])).eval())
    reference=tuple(v.cpu() for v in run())
    for k in ("M","C"):
        from models.x369_shared_tile_action import SharedTileAction
        t=tiles[k]
        setattr(core,k,(SharedTileAction(t) if t.get("layout")=="exact_dictionary_v1" else E8TileAction(t)).eval())
    if a.mode=="packed":
        if not a.archive or a.archive_sha!=h.get("dyadic_archive_sha"):
            raise ValueError("packed archive identity")
        archive=load(a.archive,a.archive_sha)
        if archive["schema"]!="cns.compact.dyadic-e8.v1" or archive["chart_sha"]!=h["chart_sha"]:
            raise ValueError("packed chart")
        for k in ("M","C"):
            a0=archive["tiles"][k];v=a0["packed"]
            code,e=v["code"].to(dev),v["exponent"].to(dev)
            literal=expand(tiles[k])
            if not torch.equal(a0["ids"],literal["ids"].cpu()) or not torch.equal(decode(code,e).view(torch.int32),literal["values"].contiguous().view(torch.int32)):
                raise ValueError("packed code does not reproduce the admitted hot weights")
            setattr(core,k,PackedE8Action(a0["ids"].to(dev),code,e,tiles[k]["rank"],a.chunk).eval())
        del archive,a0,v,code,e,literal
    del tiles,h,t
    sync();init_peak=torch.cuda.max_memory_allocated(dev) if gpu else None
    if gpu:torch.cuda.reset_peak_memory_stats(dev)
    run();sync();times=[];errors=[]
    for _ in range(a.repeats):
        sync();start=time.perf_counter();out=run();sync()
        times.append(time.perf_counter()-start)
        errors.append(max(float((v.cpu()-w).abs().max()) for v,w in zip(out,reference)))
    result=dict(schema="cns.compact.resource.v1",hot_sha=a.hot_sha,trace_sha=a.trace_sha,
        mode=a.mode,steps=len(drives),native_gpu=gpu,device=str(dev),
        architecture=getattr(torch.cuda.get_device_properties(dev),"gcnArchName",None) if gpu else None,
        median_seconds=statistics.median(times),times=times,resident_bytes=core.resident_bytes(),
        init_peak_allocated=init_peak,peak_allocated=torch.cuda.max_memory_allocated(dev) if gpu else None,
        peak_reserved=torch.cuda.max_memory_reserved(dev) if gpu else None,
        max_float_reference_error=max(errors),whole_lila_peak=False)
    with a.output.open("x") as f:json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(result),flush=True)

if __name__=="__main__":main()
