import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from scripts.x369_git_corpus_acquire import acquire

class GitCorpus(unittest.TestCase):
    def test_immutable_blob_not_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(repo), *args],
                                               stderr=subprocess.DEVNULL)
            git("init")
            git("config", "user.email", "fixture@example.invalid")
            git("config", "user.name", "fixture")
            raw = b"module A where\n"
            (repo / "A.agda").write_bytes(raw)
            git("add", "A.agda")
            git("commit", "-m", "fixture")
            rev = git("rev-parse", "HEAD").decode().strip()
            (repo / "A.agda").write_bytes(b"uncommitted")
            a = dict(id="a", family="agda", revision=rev, lineage="a", group="a",
                     split="train", git_path="A.agda", parents=[], reviewed=True,
                     sha256=hashlib.sha256(raw).hexdigest())
            def spec():
                return json.dumps(dict(schema="x369.git-corpus-selection.v1", assets=[a])).encode()
            result = acquire(spec(), repo, root / "out")
            self.assertEqual(result["assets"][0]["sha256"], a["sha256"])
            self.assertEqual((root / "out" / (a["sha256"]+".blob")).read_bytes(), raw)
            a["sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "byte mismatch"):
                acquire(spec(), repo, root / "bad")
            self.assertFalse((root / "bad").exists())
