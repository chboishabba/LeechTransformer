"""Bind exact formal-source spans and separately declared evidence assets.

No regex theorem parsing, cross-prover equality, or kernel promotion.
Span coordinates are UTF-8 byte offsets, not Lean/Agda character positions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from scripts.x369_corpus_admission import admit, digest, require, strict_json, text_id

FIELDS = {"id", "asset", "start", "end", "span_sha256", "theorem_ref",
          "goal_ref", "evidence"}

def reopen_span(raw, start, end):
    require(type(start) is int and type(end) is int and 0 <= start < end <= len(raw),
            "invalid source byte span")
    pieces = raw[:start], raw[start:end], raw[end:]
    # Require valid UTF-8 boundaries, preserving all bytes in the residual.
    for p in pieces:
        p.decode("utf-8", errors="strict")
    return pieces

def bind(root, manifest_raw, spec_raw):
    root = Path(root).resolve(strict=True)
    inventory = admit(manifest_raw, root)
    rows = {a["id"]: a for a in strict_json(manifest_raw)["assets"]}
    spec = strict_json(spec_raw)
    require(isinstance(spec, dict) and set(spec) == {"schema", "manifest_sha256", "spans"}
            and spec["schema"] == "x369.formal-spans.v1"
            and spec["manifest_sha256"] == inventory["manifest_sha256"]
            and isinstance(spec["spans"], list) and spec["spans"], "span source identity")
    out, seen = [], set()
    for s in spec["spans"]:
        require(isinstance(s, dict) and set(s) == FIELDS
                and all(text_id(s[k]) for k in ("id", "asset", "span_sha256", "theorem_ref", "goal_ref"))
                and isinstance(s["evidence"], list)
                and all(text_id(k) for k in s["evidence"])
                and len(set(s["evidence"])) == len(s["evidence"]), "span fields")
        require(s["id"] not in seen and s["asset"] in rows, "duplicate span or unknown source")
        seen.add(s["id"])
        a = rows[s["asset"]]
        require(a["family"] in {"agda", "lean"}, "not a formal source family")
        path = (root / a["path"]).resolve(strict=True)
        require(path.is_relative_to(root), "source escaped root")
        raw = path.read_bytes()
        require(digest(raw) == a["sha256"], "changed source")
        left, span, right = reopen_span(raw, s["start"], s["end"])
        require(digest(span) == s["span_sha256"], "span byte mismatch")
        require(left + span + right == raw, "span reopening failed")
        evidence = {}
        for k in s["evidence"]:
            require(k in rows and rows[k]["split"] == a["split"], "unknown or cross-split evidence")
            evidence[k] = rows[k]["sha256"]
        out.append({"span": s, "family": a["family"], "revision": a["revision"],
                    "split": a["split"], "source_sha256": a["sha256"],
                    "left_sha256": digest(left), "right_sha256": digest(right),
                    "evidence_sha256": evidence, "authority": "declared_coordinates_only",
                    "kernel_acceptance": False})
    return {"schema": "x369.formal-span-receipt.v1", "manifest_sha256": digest(manifest_raw),
            "spec_sha256": digest(spec_raw), "spans": out, "cross_prover_equivalence": False}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "manifest", "spec", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    for k in ("manifest", "spec"):
        p.add_argument("--"+k+"-sha256", required=True)
    a = p.parse_args()
    m,s = a.manifest.read_bytes(), a.spec.read_bytes()
    require(digest(m) == a.manifest_sha256 and digest(s) == a.spec_sha256, "input identity")
    receipt = bind(a.root, m, s)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True)

if __name__ == "__main__":
    main()
