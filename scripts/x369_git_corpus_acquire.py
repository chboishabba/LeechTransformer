"""Acquire explicitly selected local Git blobs into a fresh private corpus root.

No network, checkout, recursive crawling, training, or semantic promotion.
Git object bytes are not equivalent to a checked theorem or proof state.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from scripts.x369_corpus_admission import admit, digest, require, strict_json

REV = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
FIELDS = {"id", "family", "revision", "lineage", "group", "split",
          "git_path", "parents", "reviewed", "sha256"}

def git(repo, *args):
    return subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args],
                          check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=90).stdout

def acquire(spec_raw, repo, output):
    spec = strict_json(spec_raw)
    require(isinstance(spec, dict) and set(spec) == {"schema", "assets"}
            and spec["schema"] == "x369.git-corpus-selection.v1"
            and isinstance(spec["assets"], list) and spec["assets"], "selection schema")
    repo = Path(repo).resolve(strict=True)
    output = Path(output)
    require(not output.exists(), "fresh private output required")
    # Validate all source identities before creating any output.
    rows = []
    payloads = {}
    for a in spec["assets"]:
        require(isinstance(a, dict) and set(a) == FIELDS
                and a["family"] in {"agda", "lean", "algebra", "experiment"}
                and a["reviewed"] is True
                and isinstance(a["revision"], str) and REV.fullmatch(a["revision"])
                and isinstance(a["git_path"], str), "selection metadata")
        p = Path(a["git_path"])
        require(not p.is_absolute() and ".." not in p.parts and
                bool(p.parts) and ":" not in a["git_path"] and
                "\x00" not in a["git_path"], "unsafe Git path")
        rev = a["revision"]
        require(git(repo, "rev-parse", "--verify", rev+"^{commit}").decode().strip() == rev,
                "not a literal commit")
        obj = rev + ":" + a["git_path"]
        require(git(repo, "cat-file", "-t", obj).strip() == b"blob", "not a Git blob")
        raw = git(repo, "cat-file", "blob", obj)
        sha = digest(raw)
        require(sha == a["sha256"], "selected blob byte mismatch")
        # Content-addressed local filenames; no original path disclosure in inventory.
        filename = sha + ".blob"
        payloads.setdefault(filename, raw)
        rows.append({**{k: a[k] for k in FIELDS - {"git_path"}}, "path": filename})
    m = json.dumps({"schema": "x369.corpus.v1", "assets": rows},
                   sort_keys=True, indent=2).encode() + b"\n"
    output.mkdir(mode=0o700)
    # Failed admission leaves a private incomplete directory, never a PASS receipt.
    for name, raw in payloads.items():
        with (output / name).open("xb") as f:
            os.chmod(f.name, 0o600)
            f.write(raw)
    receipt = admit(m, output)
    for name, raw in (("manifest.json", m), ("inventory.json",
            (json.dumps(receipt, sort_keys=True, indent=2)+"\n").encode())):
        with (output / name).open("xb") as f:
            os.chmod(f.name, 0o600)
            f.write(raw)
    return receipt

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("selection", "repo", "output"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--selection-sha256", required=True)
    a = p.parse_args()
    raw = a.selection.read_bytes()
    require(digest(raw) == a.selection_sha256, "selection identity")
    acquire(raw, a.repo, a.output)

if __name__ == "__main__":
    main()
