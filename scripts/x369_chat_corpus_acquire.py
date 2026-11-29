"""Reviewed, text-only local ChatGPT export acquisition.

Explicit per-message byte consent, actual parent ancestry, role separation.
Never upload, read attachments, or assign mathematical authority.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from scripts.x369_corpus_admission import admit, digest, require, strict_json, text_id

def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")

def acquire(export_raw, selection_raw, output):
    spec = strict_json(selection_raw)
    require(isinstance(spec, dict) and set(spec) == {"schema", "export_sha256", "conversations"}
            and spec["schema"] == "x369.chat-selection.v1"
            and spec["export_sha256"] == digest(export_raw)
            and isinstance(spec["conversations"], list) and spec["conversations"],
            "selection/export identity")
    export = strict_json(export_raw)
    require(isinstance(export, list), "expected conversations.json array")
    by_id = {}
    for c in export:
        require(isinstance(c, dict) and text_id(c.get("id")) and c["id"] not in by_id,
                "conversation identity")
        by_id[c["id"]] = c
    rows, payloads, sources, seen = [], {}, [], set()
    for s in spec["conversations"]:
        require(isinstance(s, dict) and set(s) in ({"conversation_id", "lineage", "group", "split", "messages"},
                               {"conversation_id", "lineage", "group", "split", "messages", "excluded_ancestors"})
                and all(text_id(s[k]) for k in ("conversation_id", "lineage", "group", "split"))
                and isinstance(s["messages"], list) and s["messages"], "conversation selection")
        cid = s["conversation_id"]
        require(cid in by_id and cid not in seen, "missing/duplicate conversation selection")
        seen.add(cid)
        mapping = by_id[cid].get("mapping")
        require(isinstance(mapping, dict), "conversation mapping")
        exclusions = s.get("excluded_ancestors", {})
        require(isinstance(exclusions, dict) and all(text_id(k) and text_id(v)
                for k, v in exclusions.items()), "excluded ancestor review")
        used_exclusions = set()
        selected = {}
        for m in s["messages"]:
            require(isinstance(m, dict) and set(m) == {"node", "id", "sha256", "reviewed"}
                    and all(text_id(m[k]) for k in ("node", "id", "sha256"))
                    and m["reviewed"] is True and m["node"] not in selected, "message selection")
            selected[m["node"]] = m
        for node, m in selected.items():
            n = mapping.get(node)
            require(isinstance(n, dict) and n.get("id") == node and "parent" in n,
                    "missing or mismatched message node")
            msg = n.get("message")
            require(isinstance(msg, dict) and isinstance(msg.get("author"), dict)
                    and isinstance(msg.get("content"), dict), "missing message")
            role, content = msg["author"].get("role"), msg["content"]
            require(role in {"user", "assistant"} and content.get("content_type") == "text"
                    and isinstance(content.get("parts"), list) and content["parts"]
                    and all(isinstance(p, str) for p in content["parts"]), "unsupported message content")
            # Only text and role; exact raw source identity remains in a private sidecar.
            payload = canonical({"role": role, "parts": content["parts"]})
            sha = digest(payload)
            require(sha == m["sha256"], "reviewed message byte mismatch")
            parent = n["parent"]
            skipped = []
            visited = {node}
            while parent is not None and parent not in selected:
                require(text_id(parent) and parent not in visited, "cyclic or invalid parent")
                visited.add(parent)
                p = mapping.get(parent)
                require(isinstance(p, dict) and p.get("id") == parent and "parent" in p
                         , "missing ancestor")
                pm = p.get("message")
                if pm is not None:
                    require(isinstance(pm, dict) and isinstance(pm.get("author"), dict)
                            and pm["author"].get("role") in {"system", "developer", "tool"}
                            and exclusions.get(parent) == digest(canonical(p)),
                            "unselected nonstructural ancestor")
                    used_exclusions.add(parent)
                skipped.append({"node": parent, "node_sha256": digest(canonical(p))})
                parent = p["parent"]
            parents = [] if parent is None else [selected[parent]["id"]]
            filename = sha + ".blob"
            payloads.setdefault(filename, payload)
            rows.append(dict(id=m["id"], family="gpt", revision=sha, lineage=s["lineage"],
                             group=s["group"], split=s["split"], path=filename,
                             sha256=sha, parents=parents, reviewed=True))
            sources.append(dict(id=m["id"], conversation=cid, node=node,
                                message_id=msg.get("id"), structural_ancestors=skipped,
                                source_parent=n["parent"], role=role, sha256=sha))
        require(used_exclusions == set(exclusions), "unused excluded ancestor review")
    manifest = canonical({"schema": "x369.corpus.v1", "assets": rows})
    output = Path(output)
    output.mkdir(mode=0o700)
    for name, raw in payloads.items():
        with (output / name).open("xb") as f:
            f.write(raw)
    inventory = admit(manifest, output)
    sidecar = {"schema": "x369.chat-source-map.v1", "export_sha256": digest(export_raw),
               "selection_sha256": digest(selection_raw), "manifest_sha256": digest(manifest),
               "sources": sources, "authority": "reviewed_text_projection_only"}
    for name, raw in (("manifest.json", manifest), ("inventory.json", canonical(inventory)),
                      ("private-source-map.json", canonical(sidecar))):
        with (output / name).open("xb") as f:
            f.write(raw)
    return inventory

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("export", "selection", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--selection-sha256", required=True)
    a = p.parse_args()
    s = a.selection.read_bytes()
    require(digest(s) == a.selection_sha256, "selection identity")
    acquire(a.export.read_bytes(), s, a.output)

if __name__ == "__main__":
    main()
