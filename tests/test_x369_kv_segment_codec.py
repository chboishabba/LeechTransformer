import unittest,tempfile,os
from pathlib import Path
import numpy as np
import torch
from scripts.x369_kv_segment_codec import (pack_tensor,unpack_tensor,unframe,SegmentArchive,reopen_archive,restore,bytes_of)
from scripts.x369_p0_cache_probe import stream_generate
from scripts.x369_geometric_learning import kwargs
from models.model import LeechConfig,LeechGPT

class KVSegmentCodec(unittest.TestCase):
    def test_exact_predictors_and_wrong_baseline(self):
        rng=np.random.default_rng(43);shape=(1,2,8,24)
        for dtype,word in (("float32","<u4"),("float16","<u2")):
            a=rng.integers(0,2**(np.dtype(word).itemsize*8),size=shape,dtype=word)
            raw=a.tobytes()
            packet,options=pack_tensor(raw,shape,dtype,identity="x",baseline=raw,baseline_id="prior",
                centroid=a[...,:1,:].tobytes(),temporal=True)
            self.assertIn("previous",options);self.assertIn("lag",options);self.assertIn("centroid",options)
            self.assertEqual(unpack_tensor(packet,identity="x",baseline=raw,baseline_id="prior")[1],raw)
            self.assertEqual(unframe(packet)[0]["codec"],"previous")
            with self.assertRaises(ValueError):unpack_tensor(packet,identity="x",baseline=raw,baseline_id="wrong")
            with self.assertRaises(ValueError):unpack_tensor(packet,identity="x",baseline=bytes(len(raw)),baseline_id="prior")
    def test_actual_archive_and_reopened_continuation(self):
        torch.manual_seed(43)
        m=LeechGPT(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,moe_route_geometry="c2_c3_residual")).eval()
        authority={"model":"fixture","window":3,"retain_history":True}
        with tempfile.TemporaryDirectory() as d,torch.no_grad():
            class Captured(SegmentArchive):
                def capture(self,kv,h,logits,clock,tokens,chunks):
                    self.original=([(k.clone(),v.clone()) for k,v in kv],[x.clone() for x in h],logits.clone())
                    return super().capture(kv,h,logits,clock,tokens,chunks)
            archive=Captured(Path(d)/"run",authority,1,2)
            q=stream_generate(m,[1,2,3,4,5,6,7],4,-1,kwargs(m),"cpu",3,True,archive=archive)
            a=stream_generate(m,[1,2,3,4,5,6,7],4,-1,kwargs(m),"cpu",3,True)
            self.assertEqual(q["ids"],a["ids"])
            self.assertEqual(q["kv_archive"]["segments"],4)
            last=reopen_archive(archive.root,authority,3)
            kv,h,logits=restore(last,"cpu")
            self.assertEqual(logits.argmax(-1).item(),q["ids"][-1])
            # Compare an actual continuation at a partial segment to
            # original in-memory bytes, including recurrent successor.
            direct=archive.original
            ids=torch.tensor([[q["ids"][-1]]])
            for x,y in zip(m(ids,use_cache=True,past_key_values=kv,past_expert_histories=h,return_expert_histories=True,**kwargs(m))[:2],
                           m(ids,use_cache=True,past_key_values=direct[0],past_expert_histories=direct[1],return_expert_histories=True,**kwargs(m))[:2]):
                self.assertEqual(bytes_of(x),bytes_of(y))
            from scripts.x369_kv_segment_codec import replay_archive
            replay=replay_archive(m,archive.root,authority,3,last["segment_id"],"cpu",32)
            self.assertEqual(replay["original_tokens_replayed"],10)
            self.assertTrue(replay["original_chunks_replayed"])
            self.assertEqual(replay["original_next_token"],q["ids"][-1])
            with self.assertRaises(ValueError):reopen_archive(archive.root,{"model":"wrong"},3)


    def test_shared_fit_reopens_and_counts_snapshot(self):
        from scripts.x369_kv_fit import fit_model,FittedKV
        m=LeechGPT(LeechConfig(vocab_size=16,d_model=24,n_heads=1,n_layers=1,block_size=8,
            dropout=0.,moe_experts=2,moe_top_k=2,moe_expert_width=12,moe_route_geometry="c2_c3_residual")).eval()
        authority=dict(source_revision="m",registration_sha256="r",step=0,window=3,train_ids_sha256="t")
        rows=np.array([[1,2,3,4,5,6,7],[2,3,4,5,6,7,8]],dtype=np.int64)
        with tempfile.TemporaryDirectory() as d,torch.no_grad():
            fit=fit_model(m,rows,authority,2,"cpu")
            self.assertEqual(fit.meta["segments"],4)
            a=SegmentArchive(Path(d)/"fitrun",authority,1,2,fit)
            q=stream_generate(m,[1,2,3,4,5,6,7],4,-1,kwargs(m),"cpu",3,True,archive=a)
            self.assertEqual(q["kv_archive"]["fit_snapshot_bytes"],len(fit.packet))
            self.assertEqual(reopen_archive(a.root,authority,3)["segment_id"],a.previous["segment_id"])
            with self.assertRaises(ValueError):fit.check_scope(dict(authority,window=2),1)
