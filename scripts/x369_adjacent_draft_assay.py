"""Native same-model draft/verify assay. Not a DSpine reproduction.
Original Leech-LILA Kornienko; DSpine Zhang et al.; DASHI native weld.
Run one private prompt manifest under a hard <=90s child timeout.
"""
import argparse,json,time
from pathlib import Path
import torch
from scripts.x369_adjacent_draft import AdjacentWrite,native_draft,verified_round
from scripts.x369_plato_local import open_source,pinned,digest
from scripts.x369_source_acceptance import source_identity
from scripts.run_x369_ordered_campaign import exclusive_json


@torch.no_grad()
def run(manifest,output):
    s=json.loads(manifest.read_text())
    if s['schema']!='x369.adjacent-draft-assay.v1' or s['source']['kind']!='lila':
        raise ValueError('native LILA only')
    root=Path(__file__).resolve().parents[1]
    source_identity(root,s['source_head'])
    model,_,forward,encode,decode,eos,capacity=open_source(s['source'],manifest.parent)
    if s['source']['mode']!=('student' if model.cfg.moe_guarded_ffn else 'deployed'):
        raise ValueError('same active branch for draft and target')
    budget,block,rounds=s['max_tokens'],s['block'],s['rounds']
    if any(type(v)is not int or v<1 for v in (budget,block,rounds)) or budget>=capacity:
        raise ValueError('bounded fixed-origin budget')
    ids=list(encode(s['prompt'])) or [eos]
    if not all(0<=v<model.cfg.vocab_size for v in ids):raise ValueError('token range')
    context=ids[-(capacity-budget):]
    dev=next(model.parameters()).device
    prefix=torch.tensor([context],device=dev)
    writes=None
    if s.get('writes'):
        spec=s['writes']
        writes=torch.nn.ModuleList([AdjacentWrite(model.cfg.d_model,spec['rank']) for _ in model.blocks])
        writes.load_state_dict(torch.load(pinned(manifest.parent,spec),weights_only=True,map_location='cpu'),strict=True)
        writes.to(device=dev,dtype=next(model.parameters()).dtype).eval()
    def sync():torch.cuda.synchronize()
    sync();t=time.perf_counter();serial=[];serial_eos=False
    for _ in range(budget):
        x=torch.cat((prefix,prefix.new_tensor([serial])),1)
        token=int(forward(x)[0,-1].argmax())
        if token==eos:serial_eos=True;break
        serial.append(token)
    sync();base=time.perf_counter()-t
    out=[];trace=[];ended=False
    sync();t=time.perf_counter()
    while len(out)<budget and not ended:
        x=torch.cat((prefix,prefix.new_tensor([out])),1)
        n=min(block,budget-len(out))
        sync();a=time.perf_counter()
        draft,_=native_draft(model,x,n,rounds,writes)
        sync();draft_s=time.perf_counter()-a
        a=time.perf_counter()
        tokens,accepted,ended=verified_round(forward,x,draft,eos,budget-len(out))
        sync();verify_s=time.perf_counter()-a
        out.extend(tokens)
        trace.append(dict(proposed=n,accepted=accepted,emitted=len(tokens),draft_seconds=draft_s,verify_seconds=verify_s))
        elapsed=max(time.perf_counter()-t,1e-9)
        print(json.dumps(dict(tokens=len(out),budget=budget,rate=len(out)/elapsed,
                    eta_seconds=(budget-len(out))*elapsed/max(1,len(out)))),flush=True)
    sync();elapsed=time.perf_counter()-t
    if digest(manifest.parent/s['source']['checkpoint']['path'])!=s['source']['checkpoint']['sha256']:
        raise ValueError('source changed')
    result=dict(schema='x369.adjacent-draft-assay-receipt.v1',
        manifest_sha256=digest(manifest),serial_ids=serial,speculative_ids=out,
        serial_eos=serial_eos,speculative_eos=ended,greedy_parity=(serial==out and serial_eos==ended),
        dropped_prompt_tokens=len(ids)-len(context),serial_seconds=base,
        speculative_seconds=elapsed,rounds=trace,output=decode(out),
        release_admitted=False,full_prefix_replay=True,cache_reuse=False)
    exclusive_json(output,result)
    print(json.dumps(result,ensure_ascii=False))
    if not result['greedy_parity']:raise ValueError('native shape-dependent argmax mismatch; use original serial path')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.manifest.resolve(),a.output.resolve())
