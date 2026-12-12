"""Standard closed-book benchmark adapter, separate from the learner.

Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424.
Task definitions/scoring: EleutherAI LM Evaluation Harness and original
benchmark authors. DASHI only supplies native causal inference adapter.
https://github.com/EleutherAI/lm-evaluation-harness/docs/model_guide.md
No teacher interventions, retrieval, auxiliary signals or code execution.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def publish(path,obj):
    # Under the existing run lock. Unpublished temp files after timeout
    # are ignored; a completed receipt is never overwritten.
    if path.exists():raise FileExistsError(path)
    tmp=path.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8') as f:
        f.write(canonical(obj)+'\n');f.flush();os.fsync(f.fileno())
    os.link(tmp,path);tmp.unlink()


def worker(manifest,output):
    # Set before importing datasets/transformers/harness.
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['HF_DATASETS_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    from scripts.x369_plato_local import open_source,digest
    from scripts.x369_source_acceptance import source_identity
    from scripts.x369_benchmark_core import ClosedBook
    from scripts.x369_p0_learner import run_lock
    import torch
    import lm_eval
    from lm_eval.api.model import LM
    from lm_eval.utils import handle_non_serializable

    s=json.loads(manifest.read_text())
    if s['schema']!='x369.closed-book.v1' or s['source']['kind'] not in ('lila','hf'):
        raise ValueError('closed book source contract')
    if version('lm_eval')!=s['harness_version']:
        raise ValueError('harness version mismatch')
    if (not s['tasks'] or any(not isinstance(t,str) or not t for t in s['tasks'])
        or len(set(s['tasks']))!=len(s['tasks']) or type(s['fewshot']) is not int or s['fewshot']<0
        or type(s['seed']) is not int or (s.get('limit') is not None and
            (type(s['limit']) is not int or s['limit']<1))):
        raise ValueError('explicit tasks, fewshot, seed, and optional integer pilot limit')
    root=Path(__file__).resolve().parents[1]
    src=source_identity(root,s['source_head'])
    with run_lock(output):
        output.mkdir(parents=True,exist_ok=True)
        identity=dict(manifest_sha256=digest(manifest),source=src['head'],
                      harness=version('lm_eval'),torch=str(torch.__version__),
                      device=torch.cuda.get_device_name(0),hip=torch.version.hip)
        reg=output/'registration.json'
        if reg.exists():
            if json.loads(reg.read_text())!=identity:raise ValueError('changed benchmark registration')
        else:
            if any(output.iterdir()):raise ValueError('unregistered output')
            publish(reg,identity)
        if (output/'results.json').exists():
            print((output/'results.json').read_text());return
        cache=output/'requests';cache.mkdir(exist_ok=True)
        model,_,forward,encode,decode,eos,capacity=open_source(s['source'],manifest.parent)
        model.eval()
        backend=ClosedBook(forward,encode,decode,eos,capacity,next(model.parameters()).device)

        class NativeLM(LM):
            def __init__(self):
                super().__init__()
                self._device=backend.device
            @property
            def batch_size(self):return 1
            @property
            def max_length(self):return capacity
            @property
            def tokenizer_name(self):return identity['manifest_sha256']
            def requests(self,kind,requests,fn):
                t=time.monotonic();out=[];new=0
                for req in requests:
                    key=canonical([kind,req.args])
                    path=cache/(hashlib.sha256(key.encode()).hexdigest()+'.json')
                    if path.exists():
                        r=json.loads(path.read_text())
                        if r['key']!=key:raise ValueError('request identity mismatch')
                    else:
                        before=backend.left_truncated
                        value=fn(*req.args)
                        r=dict(key=key,value=value,truncated=backend.left_truncated-before)
                        publish(path,r);new+=1
                    if r['truncated'] and not s.get('allow_context_truncation',False):
                        raise ValueError('context exceeded; no silent short-context benchmark')
                    value=r['value'];out.append(tuple(value) if kind=='loglikelihood' else value)
                    elapsed=max(time.monotonic()-t,1e-9)
                    print(json.dumps(dict(kind=kind,done=len(out),total=len(requests),
                          new=new,rate=len(out)/elapsed,
                          eta_seconds=(len(requests)-len(out))*elapsed/len(out))),flush=True)
                return out
            def loglikelihood(self,requests,**kwargs):
                return self.requests('loglikelihood',requests,backend.conditional)
            def loglikelihood_rolling(self,requests,**kwargs):
                return self.requests('loglikelihood_rolling',requests,backend.rolling)
            def generate_until(self,requests,**kwargs):
                return self.requests('generate_until',requests,backend.generate)

        result=lm_eval.simple_evaluate(model=NativeLM(),tasks=s['tasks'],
            num_fewshot=s['fewshot'],batch_size=1,limit=s.get('limit'),
            random_seed=s['seed'],numpy_random_seed=s['seed'],torch_random_seed=s['seed'],
            fewshot_random_seed=s['seed'],apply_chat_template=False,log_samples=True,
            confirm_run_unsafe_code=False)
        if result is None:raise ValueError('no benchmark result')
        # Retain original harness metrics, configs, sample IDs/hashes, not
        # a replacement benchmark or a synthetic quality score.
        raw=json.dumps(result,default=handle_non_serializable)
        result=json.loads(raw,parse_constant=lambda _:None)
        publish(output/'results.json',dict(identity=identity,benchmark=result,
                request_cache_entries=len(list(cache.glob('*.json'))),
                closed_book=True,teacher_assisted=False,parallel_signals=False,
                context_capacity=capacity,pilot=s.get('limit') is not None))
        print((output/'results.json').read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timeout',type=float,default=90)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 0<a.timeout<=90:raise ValueError('bounded local child')
    if a.worker:worker(a.manifest.resolve(),a.output.resolve());return
    # Reinvoke same manifest/output for missing requests after timeout.
    # Original task aggregation runs only once every request returns.
    try:
        subprocess.run([sys.executable,'-m','scripts.x369_standard_bench',
            '--manifest',str(a.manifest.resolve()),'--output',str(a.output.resolve()),
            '--timeout',str(a.timeout),'--worker'],check=True,timeout=a.timeout)
    except subprocess.TimeoutExpired:
        print(json.dumps(dict(status='incomplete_timeout',resume='same manifest and output')),flush=True)
        raise SystemExit(75)


if __name__=='__main__':main()
