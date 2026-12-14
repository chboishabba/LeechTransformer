"""Regression for explicit absent evidence without a source attestation."""
import hashlib
import json
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/"scripts/x369_parallel_corpus_prepare.py"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class MissingControlTest(unittest.TestCase):
    def test_missing_control_preserves_original_transitions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);src=d/"original";src.mkdir()
            manifest=dict(schema="x369.native-corpus.v1",architecture="radix-local-v1",
                vocab=2048,tokenizer_sha256="1"*64,episode_steps=2,splits={})
            expected={}
            for i,split in enumerate(("train","development","heldout")):
                f=src/(split+".tokens")
                rows=[[3,322,292],[1072,i]]
                expected[split]=rows
                f.write_text("X369TOKENS1 2048 2\n"+"".join(
                    str(len(r))+" "+" ".join(map(str,r))+"\n" for r in rows))
                manifest["splits"][split]=dict(sha256=sha(f),windows=2,transitions=3)
            mf=src/"manifest.json";mf.write_text(json.dumps(manifest))
            base=[sys.executable,str(SCRIPT),"--prepared",str(src),
                "--prepared-sha256",sha(mf),"--width","384","--transported-history"]
            denied=subprocess.run([*base,"--output",str(d/"denied")],capture_output=True)
            self.assertNotEqual(denied.returncode,0)
            self.assertFalse((d/"denied").exists())
            partial=subprocess.run([*base,"--ablate","--alignment-sha256","2"*64,
                "--output",str(d/"partial")],capture_output=True)
            self.assertNotEqual(partial.returncode,0)
            self.assertFalse((d/"partial").exists())
            out=d/"out"
            subprocess.run([*base,"--ablate","--output",str(out)],check=True,capture_output=True)
            m=json.loads((out/"manifest.json").read_text())
            self.assertEqual(m["architecture"],"parallel-panel-v2-w384")
            self.assertTrue(m["evidence_ablation"])
            self.assertFalse(m["alignment_supplied"])
            self.assertIsNone(m["alignment_sha256"])
            self.assertIsNone(m["alignment_provenance"])
            self.assertEqual(m["source_admission"],"explicit_all_missing_control")
            for split,rows in expected.items():
                p=out/(split+".tokens")
                lines=p.read_text().splitlines()
                self.assertEqual(lines[0],"X369PARALLEL2 2048 384 2")
                for line,row in zip(lines[1:],rows):
                    exp=[len(row)-1]
                    for x,y in zip(row,row[1:]):exp.extend([x,y]+[0]*65)
                    self.assertEqual(list(map(int,line.split())),exp)
                self.assertEqual(m["splits"][split]["sha256"],sha(p))
                for k in ("context_rows","present_support_axes","authenticated_support_axes"):
                    self.assertEqual(m["splits"][split][k],0)
            other=d/"other"
            subprocess.run([*base,"--ablate","--output",str(other)],check=True,capture_output=True)
            self.assertEqual((out/"manifest.json").read_bytes(),(other/"manifest.json").read_bytes())
            compact=d/"compact"
            subprocess.run([*base,"--ablate","--compact-missing","--output",str(compact)],check=True,capture_output=True)
            cm=json.loads((compact/"manifest.json").read_text())
            self.assertEqual(cm["source_wire_format"],"X369PARALLEL2M")
            self.assertNotEqual(cm["training_identity"],m["training_identity"])
            for split,rows in expected.items():
                f=compact/(split+".tokens")
                expected_bytes=b"X369PARALLEL2M 2048 384 2\n"+b"".join(
                    struct.pack("<B"+"H"*len(r),len(r)-1,*r) for r in rows)
                self.assertEqual(f.read_bytes(),expected_bytes)
                self.assertEqual(cm["splits"][split]["sha256"],sha(f))
                for key in ("windows","transitions","original_token_stream_sha256",
                        "context_rows","present_support_axes","authenticated_support_axes"):
                    self.assertEqual(cm["splits"][split][key],m["splits"][split][key])
            denied_compact=d/"denied-compact"
            cmd=[v for v in base if v!="--transported-history"]
            p=subprocess.run([*cmd,"--ablate","--compact-missing","--output",str(denied_compact)],capture_output=True)
            self.assertNotEqual(p.returncode,0)
            self.assertFalse(denied_compact.exists())

if __name__=="__main__":unittest.main()
