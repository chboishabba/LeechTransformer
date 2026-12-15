"""Source-neutral local corpus admission; no semantic or kernel authority.
Original Leech-LILA: Anatolii Kornienko. DASHI extension.
Only explicit, reviewed local assets; never traverse a chat export automatically.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

FAMILIES = {"agda", "lean", "gpt", "slr", "gwb", "lila", "algebra", "experiment", "tinystories"}
SPLITS = {"train", "development", "heldout"}
SHA = re.compile(r"[0-9a-f]{64}")
FIELDS = {"id", "family", "revision", "lineage", "split", "path", "sha256",
          "parents", "group", "reviewed"}

def require(ok, why):
    if not ok:
        raise ValueError(why)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def strict_json(raw):
    def pairs(items):
        d = {}
        for k, v in items:
            require(k not in d, "duplicate JSON key")
            d[k] = v
        return d
    return json.loads(raw, object_pairs_hook=pairs)

def canonical_trace(trace):
    """Normalize JSON telemetry only; reject lossy/nonfinite conversions.

    Tuple/list is the sole permitted representation equivalence. Never use
    this for tensors, optimizer state, RNG state or model configuration.
    """
    def visit(x):
        if type(x) is dict:
            require(all(type(k) is str for k in x), "trace keys must be strings")
            return {k:visit(v) for k,v in x.items()}
        if type(x) in (tuple,list):
            return [visit(v) for v in x]
        require(type(x) in (str,int,float,bool,type(None)), "non-JSON trace value")
        return x
    require(type(trace) in (tuple,list), "trace must be a sequence")
    normalized=visit(trace)
    # Validate finite floating-point values before publication/comparison.
    json.dumps(normalized,allow_nan=False)
    return normalized

def trace_equal(a,b):
    return json.dumps(canonical_trace(a),sort_keys=True,allow_nan=False)==json.dumps(
        canonical_trace(b),sort_keys=True,allow_nan=False)

def text_id(x):
    return isinstance(x, str) and bool(x.strip())

def admit(manifest_raw, root):
    """Return a byte-bound index, not payloads or truth labels.
    Explicit groups must include all known cross-prover/near-duplicate relatives.
    No claim of unknown-lineage or semantic deduplication completeness.
    """
    m = strict_json(manifest_raw)
    require(isinstance(m, dict) and set(m) == {"schema", "assets"}
            and m["schema"] == "x369.corpus.v1"
            and isinstance(m["assets"], list) and m["assets"], "manifest schema")
    root = Path(root).resolve(strict=True)
    require(root.is_dir(), "local corpus root")
    rows = {}
    splits = {}
    counts = Counter()
    for a in m["assets"]:
        require(isinstance(a, dict) and set(a) == FIELDS, "asset fields")
        require(all(text_id(a[k]) for k in ("id", "revision", "lineage", "group", "path"))
                and a["family"] in FAMILIES and a["split"] in SPLITS
                and a["reviewed"] is True and isinstance(a["sha256"], str)
                and SHA.fullmatch(a["sha256"]) is not None
                and isinstance(a["parents"], list)
                and all(text_id(x) for x in a["parents"])
                and len(set(a["parents"])) == len(a["parents"]), "asset metadata")
        require(a["id"] not in rows, "duplicate asset ID")
        rel = Path(a["path"])
        require(not rel.is_absolute() and ".." not in rel.parts, "unsafe asset path")
        path = (root / rel).resolve(strict=True)
        require(path.is_relative_to(root) and path.is_file(), "asset outside root or not file")
        h = hashlib.sha256()
        size = 0
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
                size += len(chunk)
        require(h.hexdigest() == a["sha256"], "asset byte mismatch")
        for key in (("sha", a["sha256"]), ("lineage", a["lineage"]),
                    ("group", a["group"])):
            require(splits.setdefault(key, a["split"]) == a["split"],
                    "cross-split identity/lineage/group leakage")
        rows[a["id"]] = {**{k: a[k] for k in sorted(FIELDS - {"path", "reviewed"})},
                         "bytes": size}
        counts[(a["family"], a["split"])] += 1
    # Kahn traversal checks parent closure, cycles and parent split consistency.
    children = {k: [] for k in rows}
    pending = {}
    for k, a in rows.items():
        pending[k] = len(a["parents"])
        for p in a["parents"]:
            require(p in rows and rows[p]["split"] == a["split"],
                    "missing parent or cross-split trajectory")
            children[p].append(k)
    ready = sorted(k for k in rows if not pending[k])
    visited = []
    while ready:
        k = ready.pop()
        visited.append(k)
        for child in children[k]:
            pending[child] -= 1
            if pending[child] == 0:
                ready.append(child)
    require(len(visited) == len(rows), "cyclic corpus lineage")
    return {"schema": "x369.corpus.inventory.v1", "manifest_sha256": digest(manifest_raw),
            "assets": [rows[k] for k in sorted(rows)],
            "counts": [{"family": f, "split": s, "count": n}
                       for (f, s), n in sorted(counts.items())],
            "authority": "byte_identity_only", "payloads_included": False,
            "unknown_lineage_excluded": False, "kernel_acceptance": False}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    raw = a.manifest.read_bytes()
    require(digest(raw) == a.manifest_sha256, "manifest byte mismatch")
    receipt = admit(raw, a.root)
    # Fresh local receipt; never emit source text or absolute path.
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")

if __name__ == "__main__":
    main()
