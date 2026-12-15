import subprocess
import tempfile
import unittest
from pathlib import Path
from scripts.x369_formal_replay import replay
from scripts.x369_corpus_admission import digest

class FormalReplay(unittest.TestCase):
    def test_process_is_not_theorem(self):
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
            raw = b"theorem demo : True := trivial\n"
            (repo/"A.lean").write_bytes(raw)
            git("add", "A.lean")
            git("commit", "-m", "fixture")
            rev = git("rev-parse", "HEAD").decode().strip()
            fake = root/"fixture"
            fake.write_text("#!/bin/sh\nprintf fixture\n")
            fake.chmod(0o700)
            sha = digest(fake.read_bytes())
            r, out, err = replay(repo, rev, "A.lean", digest(raw), fake, sha, [], 5)
            self.assertEqual(r["returncode"], 0)
            self.assertEqual(out, b"fixture")
            self.assertFalse(r["theorem_acceptance"])
            self.assertTrue(r["postflight_clean_and_pinned"])
            (repo/"A.lean").write_bytes(b"dirty")
            with self.assertRaisesRegex(ValueError, "clean pinned"):
                replay(repo, rev, "A.lean", digest(raw), fake, sha, [], 5)
