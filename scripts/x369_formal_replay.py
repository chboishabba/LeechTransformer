"""Run a locally approved, pinned prover command in an isolated clean worktree.

A process result is NOT theorem-level acceptance: imported axioms, sorry,
toolchain dependencies, and actual proof-state interpretation remain separate.
Never take executable arguments from a chat/corpus record.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
from scripts.x369_corpus_admission import digest, require
from scripts.x369_git_corpus_acquire import git, REV

def replay(repo, revision, source, source_sha, compiler, compiler_sha, args, seconds):
    repo = Path(repo).resolve(strict=True)
    compiler = Path(compiler).resolve(strict=True)
    require(compiler.is_file() and digest(compiler.read_bytes()) == compiler_sha,
            "compiler binary identity")
    require(REV.fullmatch(revision) is not None and 0 < seconds <= 90,
            "literal revision and bounded timeout required")
    rel = Path(source)
    require(not rel.is_absolute() and ".." not in rel.parts and bool(rel.parts)
            and not source.startswith("-") and ":" not in source, "unsafe source path")
    require(rel.suffix in {".lean", ".agda"}, "formal source suffix")
    def preflight():
        require(git(repo, "rev-parse", "HEAD").decode().strip() == revision
                and not git(repo, "status", "--porcelain"), "clean pinned worktree required")
        file = (repo / rel).resolve(strict=True)
        require(file.is_relative_to(repo) and file.is_file(), "source outside repo")
        raw = file.read_bytes()
        require(digest(raw) == source_sha and git(repo, "cat-file", "blob", revision+":"+source) == raw,
                "source byte identity")
    preflight()
    cmd = [str(compiler), *args, source]
    try:
        p = subprocess.run(cmd, cwd=repo, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=seconds)
        status, rc, stdout, stderr = "exited", p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        status, rc, stdout, stderr = "timeout", None, e.stdout or b"", e.stderr or b""
    unchanged = True
    try:
        preflight()
        require(digest(compiler.read_bytes()) == compiler_sha, "compiler changed")
    except (ValueError, OSError, subprocess.SubprocessError):
        unchanged = False
    receipt = {"schema": "x369.local-prover-process.v1", "revision": revision,
               "source": source, "source_sha256": source_sha, "compiler_sha256": compiler_sha,
               "argv": cmd, "seconds": seconds, "status": status, "returncode": rc,
               "stdout_sha256": digest(stdout), "stderr_sha256": digest(stderr),
               "postflight_clean_and_pinned": unchanged,
               "authority": "local_process_observation_only",
               "import_closure_certified": False, "theorem_acceptance": False,
               "proof_state_replay": False}
    return receipt, stdout, stderr

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("repo", "compiler", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    for k in ("revision", "source", "source-sha256", "compiler-sha256"):
        p.add_argument("--"+k, required=True)
    p.add_argument("--compiler-arg", action="append", default=[])
    p.add_argument("--seconds", type=int, default=90)
    a = p.parse_args()
    require(not a.output.exists(), "fresh output required")
    r, out, err = replay(a.repo, a.revision, a.source, a.source_sha256,
                         a.compiler, a.compiler_sha256, a.compiler_arg, a.seconds)
    a.output.mkdir(mode=0o700)
    for name, raw in (("stdout.log", out), ("stderr.log", err),
                      ("receipt.json", json.dumps(r, sort_keys=True, indent=2).encode())):
        with (a.output / name).open("xb") as f:
            f.write(raw)
    if r["status"] != "exited" or r["returncode"] != 0 or not r["postflight_clean_and_pinned"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
