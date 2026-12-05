"""Read-only research trajectory projection from admitted corpus and explicit links.

Each transition is an observation of research activity, not a proof or semantic
promotion. Cross-prover correspondence must be established by its own owner.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from scripts.x369_corpus_admission import admit, digest, require, strict_json, text_id

MOVES = {"think", "look", "test", "act"}
OUTCOMES = {"refined", "closed_for_consumer", "physically_executed", "unresolved", "rejected"}
FIELDS = {"id", "before", "after", "goal", "action", "consumer", "residual",
          "kind", "outcome", "evidence"}

def project(inventory, link_raw):
    links = strict_json(link_raw)
    require(isinstance(links, dict) and set(links) == {"schema", "manifest_sha256", "edges"}
            and links["schema"] == "x369.research-links.v1"
            and links["manifest_sha256"] == inventory["manifest_sha256"]
            and isinstance(links["edges"], list), "link source identity")
    assets = {a["id"]: a for a in inventory["assets"]}
    seen = set()
    output = []
    for e in links["edges"]:
        require(isinstance(e, dict) and set(e) == FIELDS and
                all(text_id(e[k]) for k in FIELDS - {"evidence"}) and
                isinstance(e["evidence"], list) and
                all(text_id(k) for k in e["evidence"]) and
                len(set(e["evidence"])) == len(e["evidence"]) and
                e["kind"] in MOVES and e["outcome"] in OUTCOMES, "edge fields")
        require(e["id"] not in seen, "duplicate edge")
        seen.add(e["id"])
        refs = [e["before"], e["after"], *e["evidence"]]
        require(all(k in assets for k in refs), "unbound evidence or endpoint")
        a, b = assets[e["before"]], assets[e["after"]]
        require(a["id"] in b["parents"], "not a declared direct historical edge")
        require(all(assets[k]["split"] == a["split"] for k in refs),
                "cross-split evidence")
        require(e["outcome"] not in {"closed_for_consumer", "physically_executed"}
                or bool(e["evidence"]), "claimed closure/execution without evidence reference")
        # All labels are supplied observations, not independently accepted.
        output.append({"edge": e, "split": a["split"],
                       "source_sha256": {k: assets[k]["sha256"] for k in sorted(set(refs))},
                       "authority": "declared_unverified", "verified_outcome": None})
    return {"schema": "x369.research-trajectory.v1",
            "manifest_sha256": inventory["manifest_sha256"],
            "links_sha256": digest(link_raw), "edges": output,
            "kernel_acceptance": False, "semantic_authority": False}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "root", "links", "output"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--links-sha256", required=True)
    a = p.parse_args()
    m, l = a.manifest.read_bytes(), a.links.read_bytes()
    require(digest(m) == a.manifest_sha256 and digest(l) == a.links_sha256,
            "input identity")
    receipt = project(admit(m, a.root), l)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")

if __name__ == "__main__":
    main()
