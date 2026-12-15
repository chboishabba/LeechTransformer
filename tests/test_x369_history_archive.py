"""CPU-only chronological archive and receipt-attested index regressions."""
import hashlib
import io
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch
from scripts.x369_history_extension import archive_union,INDEX_NAME,INDEX_HEADER


def digest(raw):return hashlib.sha256(raw).hexdigest()
def row(g,a):return struct.pack('<I4H',g,a,1,2,3)

class ArchiveIndexTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name);self.base=self.root/'base';self.base.mkdir()
        self.m=dict(vocab=81,original_row_length=4,splits={})
        self.rows={'train':[row(0,4),row(1,5)],'development':[row(0,6)],'heldout':[row(0,7)]}
        for split,rows in self.rows.items():
            raw=f'X369HISTORY1 81 {len(rows)} 4\n'.encode()+b''.join(rows)
            (self.base/(split+'.tokens')).write_bytes(raw)
            self.m['splits'][split]=dict(windows=len(rows),transitions=3*len(rows),
                asset_groups=len(set(r[:4] for r in rows)),sha256=digest(raw))
        self.next=self.root/'next';self.next.mkdir()
        with (self.next/'train.tokens').open('wb') as f,(self.next/INDEX_NAME).open('wb') as ix:
            h,_,_,n,meta=archive_union(self.base,self.m,[row(2,8)],f,index_output=ix)
        self.nm={**self.m,'splits':{**self.m['splits'],'train':dict(windows=n,transitions=3*n,asset_groups=3,sha256=h)},'window_index':meta}
        for split in ('development','heldout'):shutil.copyfile(self.base/(split+'.tokens'),self.next/(split+'.tokens'))
    def run_union(self,added,reuse):
        f=io.BytesIO();ix=io.BytesIO()
        result=archive_union(self.next,self.nm,added,f,index_output=ix,reuse_index=reuse)
        return result,f.getvalue(),ix.getvalue()
    def test_exact_reuse_no_sqlite_rebuild(self):
        expected=self.run_union([row(3,9),row(4,10)],False)
        with patch('sqlite3.connect',side_effect=AssertionError('old index rebuilt')):
            actual=self.run_union([row(3,9),row(4,10)],True)
        self.assertEqual(actual,expected)
        self.assertEqual(actual[1],b'X369HISTORY1 81 5 4\n'+b''.join(self.rows['train']+[row(2,8),row(3,9),row(4,10)]))
        self.assertEqual(actual[0][-1]['sha256'],digest(actual[2]))
    def test_collisions_and_group_refusals(self):
        for reuse in (False,True):
            for added in ([row(3,4)],[row(3,6)],[row(3,7)],[row(3,8)],
                          [row(3,9),row(4,9)],[row(2,10)],[row(4,10)]):
                with self.subTest(reuse=reuse,added=added),self.assertRaises(ValueError):self.run_union(added,reuse)
    def test_tampered_index_refused_even_with_canonical_shape(self):
        path=self.next/INDEX_NAME;raw=path.read_bytes()
        for bad in (raw[:-1],raw+b'0',raw[:len(INDEX_HEADER)]+b'\0'*32+raw[len(INDEX_HEADER)+32:]):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):self.run_union([row(3,9)],True)
        path.write_bytes(raw)
        self.assertEqual(self.run_union([row(3,9)],True),self.run_union([row(3,9)],False))
    def test_tampered_train_and_evaluation_refused(self):
        for split in ('train','development','heldout'):
            p=self.next/(split+'.tokens');raw=p.read_bytes();p.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
            with self.subTest(split=split),self.assertRaises(ValueError):self.run_union([row(3,9)],True)
            p.write_bytes(raw)

if __name__=='__main__':unittest.main()
