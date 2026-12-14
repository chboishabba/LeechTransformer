"""Original chronological source export: no rejoining shuffled resets."""
import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np
from scripts.x369_native_corpus_run import history_prepare,digest,decode_quality_reports

class HistorySourceTest(unittest.TestCase):
    def test_original_rows_and_asset_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/"src";src.mkdir()
            p=dict(schema="x369.local-token-windows.v1",objective="ordinary next-token prediction",
                known_lineage_isolation=True,vocab=81,length=4,counts={},index={},array_sha256={},
                manifest_sha256="a"*64,tokenizer_sha256="b"*64)
            rows=np.array([[7,3,2,1],[4,6,8,0]],dtype=np.int64)
            for split in ("train","development","heldout"):
                f=src/(split+"_ids.npy");np.save(f,rows,allow_pickle=False)
                p["counts"][split]=2;p["array_sha256"][split]=digest(f)
                p["index"][split]=[dict(asset=split+"-asset",token_start=4),dict(asset=split+"-asset",token_start=0)]
            pf=src/"provenance.json";pf.write_text(json.dumps(p))
            a=SimpleNamespace(windows=src,output=root/"out",provenance_sha256=digest(pf))
            with contextlib.redirect_stdout(io.StringIO()):history_prepare(a)
            m=json.loads((a.output/"manifest.json").read_text())
            for split in ("train","development","heldout"):
                f=a.output/(split+".tokens")
                self.assertEqual(f.read_bytes(),b"X369HISTORY1 81 2 4\n"+
                    b"".join(struct.pack("<I4H",0,*row) for row in rows))
                self.assertEqual(m["splits"][split]["transitions"],6)
                self.assertEqual(m["splits"][split]["sha256"],digest(f))
            p["index"]["development"][0]["asset"]="train-asset"
            pf.write_text(json.dumps(p));a.provenance_sha256=digest(pf);a.output=root/"bad"
            with self.assertRaises(ValueError):history_prepare(a)
            self.assertFalse(a.output.exists())
    def test_prompt_decode_uses_original_order(self):
        class Tokenizer:
            def decode(self,ids):return ",".join(map(str,ids))
        out=decode_quality_reports([dict(schema="x369.history-quality.v1",
            samples=[dict(prompt_ids=[7,3,2],tokens=[1,4])])],Tokenizer(),81)
        self.assertEqual(out[0]["prompt"],"7,3,2")
        self.assertEqual(out[0]["tokens_text"],"1,4")
if __name__=="__main__":unittest.main()
