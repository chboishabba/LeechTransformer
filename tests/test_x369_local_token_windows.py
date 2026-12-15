import json
import tempfile
import unittest
from pathlib import Path
from scripts.x369_corpus_admission import digest
from scripts.x369_local_token_windows import windows

class Tok:
    def get_piece_size(self): return 256
    def unk_id(self): return 0
    def encode(self,s): return list(s.encode())
class LocalWindows(unittest.TestCase):
    def test_windows_and_normalization_collision(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); assets=[]
            for name,split,raw in (("a","train",b"abcdABCD"),("b","heldout",b"abcdWXYZ"),
                                   ("c","development",b"0123")):
                (root/name).write_bytes(raw)
                assets.append(dict(id=name,family="lean",revision=name,lineage=name,group=name,
                    split=split,path=name,sha256=digest(raw),parents=[],reviewed=True))
            m=json.dumps(dict(schema="x369.corpus.v1",assets=assets)).encode()
            kw=dict(length=4,counts=dict(train=1,development=1,heldout=1),seed=41)
            a,r=windows(root,m,Tok(),**kw)
            b,s=windows(root,m,Tok(),**kw)
            self.assertEqual(a["train"].tolist(),[list(b"ABCD")])
            self.assertEqual(a["heldout"].tolist(),[list(b"WXYZ")])
            self.assertEqual(r,s)
            self.assertEqual(a["train"].tolist(),b["train"].tolist())
            kw["counts"]["train"]=2
            with self.assertRaisesRegex(ValueError,"insufficient"): windows(root,m,Tok(),**kw)
    def test_monotone_occurrence_append_keeps_original_selected_order(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);assets=[]
            def put(name,split,raw):
                (root/name).write_bytes(raw)
                assets.append(dict(id=name,family="lean",revision=name,lineage=name,group=name,
                    split=split,path=name,sha256=digest(raw),parents=[],reviewed=True))
            def manifest():return json.dumps(dict(schema="x369.corpus.v1",assets=assets)).encode()
            put("a","train",b"ABCD1234");put("b","development",b"DEFG");put("c","heldout",b"HIJK")
            kw=dict(length=4,counts=dict(train=1,development=1,heldout=1),seed=41)
            old,p=windows(root,manifest(),Tok(),**kw)
            put("d","train",b"LMNOPQRS");kw["counts"]=dict(train=4,development=1,heldout=1)
            new,q=windows(root,manifest(),Tok(),prior=(p,old),**kw)
            self.assertEqual(new["train"][:1].tolist(),old["train"].tolist())
            self.assertEqual(q["index"]["train"][:1],p["index"]["train"])
            for split in ("development","heldout"):
                self.assertEqual(new[split].tolist(),old[split].tolist())
            bad={**old,"train":old["train"].copy()};bad["train"][0,0]^=1
            with self.assertRaisesRegex(ValueError,"prior occurrence"):
                windows(root,manifest(),Tok(),prior=(p,bad),**kw)
