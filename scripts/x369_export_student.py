"""Export an explicit student-only active checkpoint as unguarded standalone.

Original Leech-LILA: Anatolii Kornienko. DASHI guarded path erasure.
The original guarded checkpoint is never modified. This is storage
erasure of a bypassed branch, not a new distilled model or release gate.
"""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from scripts.x369_student_erasure import erase_student_state
from scripts.x369_p0_active import load_model,mode_contract
from scripts.x369_plato_local import pinned,digest
from scripts.x369_deployment_tiers import resident_inventory
from scripts.train_lila_dense_gpu_smoke import assert_gpu
from scripts.x369_source_acceptance import source_identity
from scripts.run_x369_ordered_campaign import exclusive_json


@torch.no_grad()
def snapshot(model,mode,rows):
    model.eval()
    kw=mode_contract(model,mode)['forward_kwargs']
    out=model(rows,return_expert_histories=True,**kw)
    if len(out)!=5 or out[4] is None:
        raise ValueError('native active histories required')
    values=[out[0],out[1],*out[4]]
    if any(not isinstance(v,torch.Tensor) or not bool(torch.isfinite(v).all()) for v in values):
        raise ValueError('finite actual output and histories')
    return [v.detach().cpu().clone() for v in values]


def run(manifest,output):
    s=json.loads(manifest.read_text());base=manifest.parent
    if s['schema']!='x369.student-erasure.v1' or s['source']['mode']!='student':
        raise ValueError('explicit student-only source')
    if output.exists() or output.with_suffix('.receipt.json').exists():
        raise FileExistsError('fresh artifact required')
    source_identity(Path(__file__).resolve().parents[1],s['source_head'])
    gpu=assert_gpu()
    if not str(gpu['architecture']).startswith('gfx803'):raise ValueError('native gfx803 required')
    source=s['source']
    cp=pinned(base,source['checkpoint'])
    config=pinned(base,source['config']) if source.get('config') else None
    rows=np.load(pinned(base,s['probe_ids']),allow_pickle=False)
    if rows.ndim!=2 or not 1<=rows.shape[0]<=8 or not 1<=rows.shape[1]<=32 or rows.dtype.kind not in 'iu':
        raise ValueError('bounded independently reviewed token probes')
    model=load_model(cp,config).to('cuda:0')
    if rows.min()<0 or rows.max()>=model.cfg.vocab_size or rows.shape[1]>model.cfg.block_size:
        raise ValueError('probe token range')
    ids=torch.as_tensor(rows,dtype=torch.long,device='cuda:0')
    before=resident_inventory(model)
    expected=snapshot(model,'student',ids)
    model.to('cpu')
    state,cfg,report=erase_student_state(model.state_dict(),dataclasses.asdict(model.cfg))
    del model
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.student-erasure-',dir=output.parent) as d:
        path=Path(d)/'student.pt'
        torch.save(dict(model_state_dict=state,config=cfg),path)
        del state
        torch.cuda.empty_cache()
        compact=load_model(path).to('cuda:0')
        got=snapshot(compact,'deployed',ids)
        if len(got)!=len(expected) or any(not torch.equal(a,b) for a,b in zip(expected,got)):
            raise ValueError('student branch output/history parity failed; no checkpoint published')
        after=resident_inventory(compact)
        if sum(after['resident_bytes_by_device'].values())>=sum(before['resident_bytes_by_device'].values()):
            raise ValueError('no resident storage reduction')
        if digest(cp)!=source['checkpoint']['sha256']:
            raise ValueError('original checkpoint changed')
        os.link(path,output)
        receipt=dict(schema='x369.student-erasure-receipt.v1',source_sha256=digest(cp),
          output_sha256=digest(output),source_bytes=cp.stat().st_size,output_bytes=output.stat().st_size,
          before=before,after=after,erasure=report,probe_ids_sha256=s['probe_ids']['sha256'],
          probe_shape=list(rows.shape),bitwise_logits_hidden_history=True,
          source_mode='student',target_mode='deployed',optimizer_resume=False,
          guarded_quality_equivalence=False,release_admitted=False)
        exclusive_json(output.with_suffix('.receipt.json'),receipt)
        print(json.dumps(receipt,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.manifest.resolve(),a.output.resolve())
