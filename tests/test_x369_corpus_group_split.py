import tempfile,unittest,json
from pathlib import Path
from scripts.x369_corpus_group_split import split_manifest
from scripts.x369_corpus_admission import digest
class GroupSplit(unittest.TestCase):
    def test_transitive(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rows=[]
            for i in range(6):
                data=str(i).encode();p=root/str(i);p.write_bytes(data)
                rows.append(dict(id=str(i),family="agda",revision="r",lineage=str(i),
                    group="shared" if i in (0,1) else str(i),path=str(i),sha256=digest(data),
                    parents=["1"] if i==2 else [],reviewed=True))
            raw=json.dumps(dict(schema="x369.corpus-unsplit.v1",new_pool_attested=True,assets=rows)).encode()
            a,r=split_manifest(raw,root,41,.2,.2)
            s={v["id"]:v["split"] for v in json.loads(a)["assets"]}
            self.assertEqual(s["0"],s["1"]);self.assertEqual(s["1"],s["2"])
            self.assertEqual(set(s.values()),{"train","development","heldout"})
            self.assertEqual(split_manifest(raw,root,41,.2,.2)[0],a)
