#!/usr/bin/env python3
"""Prepare domain-tagged X369HISTORY1 shards (domain_id in top 8 bits of group_id),
strictly disjoint from development.tokens, heldout.tokens, and /var/tmp/x369_domain_heldouts.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
import sentencepiece as spm

from prepare_x369_domain_heldouts import (
    iter_nemotron,
    iter_openmath,
    iter_repo_proofs,
    iter_tinystories,
    read_history_windows,
    write_history_shard,
)

DOMAIN_IDS = {"agda": 1, "lean": 2, "openmath": 3, "tinystories": 4}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, default=Path("/var/tmp/leech-lila-h2/vocab/e8_morpheme_.model"))
    ap.add_argument("--base-dir", type=Path, default=Path("/var/tmp/x369_s7_prep"))
    ap.add_argument("--heldouts-dir", type=Path, default=Path("/var/tmp/x369_domain_heldouts"))
    ap.add_argument("--raw-dir", type=Path, default=Path("/var/tmp/x369_curriculum_raw"))
    ap.add_argument("--tinystories", type=Path, default=Path("/var/tmp/x369_ts_raw/TinyStoriesV2-GPT4-valid.txt"))
    ap.add_argument("--agda-dir", type=Path, default=Path("/home/c/Documents/code/dashi_agda/DASHI"))
    ap.add_argument("--lean-dir", type=Path, default=Path("/home/c/Documents/code/dashi_lean4"))
    ap.add_argument("--output-dir", type=Path, default=Path("/var/tmp/x369_domain_tagged_shards"))
    ap.add_argument("--shard-windows", type=int, default=32768)
    ap.add_argument("--max-shards", type=int, default=12)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    vocab = sp.get_piece_size()
    win_len = 64

    seen: set[bytes] = set()
    for p in [args.base_dir / "development.tokens", args.base_dir / "heldout.tokens",
              args.base_dir / "train.tokens", *sorted(args.heldouts_dir.glob("heldout_*.tokens"))]:
        if p.exists():
            seen |= read_history_windows(p)

    sources = [
        ("agda", iter_repo_proofs(args.agda_dir, ".agda")),
        ("lean", iter_repo_proofs(args.lean_dir, ".lean")),
        ("tinystories", iter_tinystories(args.tinystories)),
        ("lean", iter_nemotron(args.raw_dir / "nemotron_lean_120m.jsonl")),
        ("openmath", iter_openmath(args.raw_dir / "openmath_cot.jsonl")),
    ]

    active = [(dom, iter(src)) for dom, src in sources]
    shard_idx = 1
    gid = 1
    buf: list[tuple[int, bytes]] = []
    dom_counts: dict[str, int] = {}
    shards = []
    # Balance by window count: each round-robin turn pulls up to 64 windows per domain
    while active and shard_idx <= args.max_shards:
        next_active = []
        for dom, it in active:
            pulled = 0
            exhausted = False
            while pulled < 64:
                try:
                    text = next(it)
                except StopIteration:
                    exhausted = True
                    break
                gid += 1
                tagged_gid = (DOMAIN_IDS[dom] << 24) | (gid & 0xFFFFFF)
                ids = sp.encode(text, out_type=int)
                for off in range(0, len(ids) - win_len + 1, win_len):
                    tb = struct.pack(f"<{win_len}H", *ids[off : off + win_len])
                    if tb in seen:
                        continue
                    seen.add(tb)
                    buf.append((tagged_gid, tb))
                    dom_counts[dom] = dom_counts.get(dom, 0) + 1
                    pulled += 1
                    if len(buf) >= args.shard_windows:
                        out_p = args.output_dir / f"shard_{shard_idx:02d}.tokens"
                        write_history_shard(out_p, vocab, win_len, buf)
                        shards.append({"shard": shard_idx, "path": str(out_p), "windows": len(buf)})
                        buf.clear()
                        shard_idx += 1
                        if shard_idx > args.max_shards:
                            break
                if shard_idx > args.max_shards:
                    break
            if not exhausted:
                next_active.append((dom, it))
            if shard_idx > args.max_shards:
                break
        active = next_active

    print(json.dumps({"shards": len(shards), "transitions": sum(s["windows"] * 63 for s in shards),
                      "domain_windows": dom_counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
