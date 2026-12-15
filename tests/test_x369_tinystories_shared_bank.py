"""Local TinyStories admission and shared-token bank regressions."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.x369_corpus_admission import digest
from scripts.x369_tinystories_acquire import acquire
from scripts.x369_local_token_windows import windows
from scripts.x369_tinystories_reverse_bank import build
from scripts.x369_capture_reverse_keys import read_bank

class Tokenizer:
    def get_piece_size(self):return 256
    def unk_id(self):return 0
    def encode(self,text):return list(text.encode("ascii"))

def encode(x):return json.dumps(x,sort_keys=True).encode()

class TinyStories(unittest.TestCase):
    def fixture(self,root):
        rows=[dict(id=str(i),text=chr(65+i)*4+"abcdefgh",group=str(i),split=s)
            for i,s in enumerate(("train","train","development","heldout"))]
        raw=b"\n".join(map(encode,rows))
        spec=dict(schema="x369.tinystories-shard.v1",reviewed=True,revision="fixture",
            license="fixture",sha256=digest(raw))
        acquire(raw,spec,root)
        m=(root/"manifest.json").read_bytes()
        counts=dict(train=2,development=1,heldout=1)
        arr,prov=windows(root,m,Tokenizer(),length=12,counts=counts,seed=41)
        prov["tokenizer_sha256"]="0"*64
        prov["array_sha256"]={}
        for s,a in arr.items():
            p=root/(s+"_ids.npy");np.save(p,a,allow_pickle=False)
            prov["array_sha256"][s]=digest(p.read_bytes())
        return m,prov,counts
    def test_same_token_bank(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"shard";m,p,counts=self.fixture(root)
            b,v,r=build(root,encode(p),m,prefix=4,length=12,counts=counts,seed=41)
            self.assertEqual(v["lila_token_ids"],[[i] for i in range(256)])
            self.assertEqual(len(b),4)
            q=root/"bank.json";q.write_bytes(encode(b))
            self.assertEqual(read_bank(q,256,12),b)
            for row,src in zip(b,r["rows"]):
                arr=np.load(root/(src["split"]+"_ids.npy"))
                self.assertEqual(row["prefix"]+row["answer"],arr[src["row"]].tolist())
            a=root/"train_ids.npy"
            x=np.load(a);x[0,0]^=1;np.save(a,x)
            with self.assertRaises(ValueError):build(root,encode(p),m,prefix=4,length=12,counts=counts,seed=41)
    def test_cross_split_group_refusal(self):
        with tempfile.TemporaryDirectory() as t:
            rows=[dict(id=str(i),text=str(i),group="shared",split=s) for i,s in enumerate(("train","heldout"))]
            raw=b"\n".join(map(encode,rows))
            with self.assertRaises(ValueError):acquire(raw,dict(schema="x369.tinystories-shard.v1",
                reviewed=True,revision="fixture",license="fixture",sha256=digest(raw)),Path(t)/"bad")
    def test_duplicate_prompt_refusal(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"shard";m,p,counts=self.fixture(root)
            f=root/"heldout_ids.npy";x=np.load(f);x[0,:4]=np.load(root/"train_ids.npy")[0,:4];np.save(f,x)
            p["array_sha256"]["heldout"]=digest(f.read_bytes())
            with self.assertRaises(ValueError):build(root,encode(p),m,prefix=4,length=12,counts=counts,seed=41)
if __name__=="__main__":unittest.main()
