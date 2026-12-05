"""Reopen multiple admitted source batches as one leakage-checked corpus.
No payload copying, semantic interpretation, or authority promotion.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from scripts.x369_corpus_admission import admit, digest, require, strict_json, text_id

def combine(root, spec_raw):
    root = Path(root).resolve(strict=True)
    spec = strict_json(spec_raw)
    require(isinstance(spec, dict) and set(spec) == {"schema", "batches"}
            and spec["schema"] == "x369.corpus-union.v1"
            and isinstance(spec["batches"], list) and spec["batches"], "union schema")
    rows, seen = [], set()
    for b in spec["batches"]:
        require(isinstance(b, dict) and set(b) == {"manifest", "sha256"}
                and text_id(b["manifest"]) and text_id(b["sha256"]), "batch fields")
        rel = Path(b["manifest"])
        require(not rel.is_absolute() and ".." not in rel.parts, "unsafe manifest path")
        path = (root / rel).resolve(strict=True)
        require(path.is_relative_to(root) and path not in seen, "outside or duplicate batch")
        seen.add(path)
        raw = path.read_bytes()
        require(digest(raw) == b["sha256"], "batch manifest identity")
        admit(raw, path.parent)
        for a in strict_json(raw)["assets"]:
            full = (path.parent / a["path"]).resolve(strict=True)
            require(full.is_relative_to(root), "asset outside union")
            rows.append({**a, "path": str(full.relative_to(root))})
    m = json.dumps({"schema": "x369.corpus.v1", "assets": rows},
                   sort_keys=True, separators=(",", ":")).encode()
    receipt = admit(m, root)
    return m, receipt

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "spec", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--spec-sha256", required=True)
    a = p.parse_args()
    raw = a.spec.read_bytes()
    require(digest(raw) == a.spec_sha256, "union selection identity")
    m, r = combine(a.root, raw)
    a.output.mkdir(mode=0o700)
    with (a.output / "manifest.json").open("xb") as f:
        f.write(m)
    with (a.output / "inventory.json").open("x", encoding="utf-8") as f:
        json.dump(r, f, sort_keys=True)

if __name__ == "__main__":
    main()
