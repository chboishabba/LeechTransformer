#!/usr/bin/env python3
"""Prepare disjoint per-domain held-out eval splits and additional training shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
import sentencepiece as spm


def read_history_windows(path: Path) -> set[bytes]:
    seen: set[bytes] = set()
    with path.open("rb") as f:
        hdr = f.readline().decode("utf-8").split()
        assert hdr[0] == "X369HISTORY1"
        total_win, win_len = int(hdr[2]), int(hdr[3])
        stride = 4 + 2 * win_len
        for _ in range(total_win):
            row = f.read(stride)
            if len(row) < stride:
                break
            seen.add(row[4:])
    return seen


def write_history_shard(path: Path, vocab: int, win_len: int, windows: list[tuple[int, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tokens.tmp")
    with tmp.open("wb") as f:
        f.write(f"X369HISTORY1 {vocab} {len(windows)} {win_len}\n".encode("utf-8"))
        for group_id, tok_bytes in windows:
            f.write(struct.pack("<I", group_id))
            f.write(tok_bytes)
    tmp.replace(path)


def iter_nemotron(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = f"{row.get('lean_header') or ''}\n{row.get('formal_statement') or ''}\n-- {row.get('problem') or ''}".strip()
            if "Error Message:" in text or "unknown constant" in text:
                continue
            yield text


def iter_openmath(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = f"Problem: {row.get('problem') or ''}\nSolution: {row.get('solution') or ''}".strip()
            if text:
                yield text


def iter_tinystories(path: Path):
    if not path.exists():
        return
    buf: list[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "<|endoftext|>" in line:
                parts = line.split("<|endoftext|>")
                buf.append(parts[0])
                t = "".join(buf).strip()
                if t:
                    yield t
                buf = [parts[-1]]
            else:
                buf.append(line)
    tail = "".join(buf).strip()
    if tail:
        yield tail


def iter_repo_proofs(root: Path, ext: str):
    if not root.exists():
        return
    for p in sorted(root.rglob(f"*{ext}")):
        if any(part.startswith(".") or part in ("_build", ".lake", "target") for part in p.parts):
            continue
        try:
            t = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if t:
            yield t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, default=Path("/var/tmp/leech-lila-h2/vocab/e8_morpheme_.model"))
    ap.add_argument("--base-dir", type=Path, default=Path("/var/tmp/x369_s7_prep"))
    ap.add_argument("--existing-shards-dir", type=Path, default=Path("/var/tmp/x369_scaled_shards"))
    ap.add_argument("--raw-dir", type=Path, default=Path("/var/tmp/x369_curriculum_raw"))
    ap.add_argument("--tinystories", type=Path, default=Path("/var/tmp/x369_ts_raw/TinyStoriesV2-GPT4-valid.txt"))
    ap.add_argument("--agda-dir", type=Path, default=Path("/home/c/Documents/code/dashi_agda/DASHI"))
    ap.add_argument("--lean-dir", type=Path, default=Path("/home/c/Documents/code/dashi_lean4"))
    ap.add_argument("--heldout-dir", type=Path, default=Path("/var/tmp/x369_domain_heldouts"))
    ap.add_argument("--extra-shards-dir", type=Path, default=Path("/var/tmp/x369_scaled_shards_part2"))
    ap.add_argument("--heldout-windows", type=int, default=256)
    ap.add_argument("--shard-windows", type=int, default=32768)
    ap.add_argument("--max-extra-shards", type=int, default=12)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    vocab = sp.get_piece_size()
    win_len = 64

    seen: set[bytes] = set()
    for p in [args.base_dir / "development.tokens", args.base_dir / "heldout.tokens", args.base_dir / "train.tokens",
              *sorted(args.existing_shards_dir.glob("shard_*.tokens"))]:
        if p.exists():
            seen |= read_history_windows(p)

    # 1. Build 4 disjoint domain held-out splits (reverse-iterate or skip early docs so heldouts are unseen)
    domain_iters = {
        "agda": iter_repo_proofs(args.agda_dir, ".agda"),
        "lean": iter_repo_proofs(args.lean_dir, ".lean"),
        "openmath": iter_openmath(args.raw_dir / "openmath_cot.jsonl"),
        "tinystories": iter_tinystories(args.tinystories),
    }

    heldout_summary = {}
    gid = 500000
    for name, it in domain_iters.items():
        buf: list[tuple[int, bytes]] = []
        for text in it:
            gid += 1
            ids = sp.encode(text, out_type=int)
            added = False
            for off in range(0, len(ids) - win_len + 1, win_len):
                tb = struct.pack(f"<{win_len}H", *ids[off : off + win_len])
                if tb in seen:
                    continue
                seen.add(tb)
                buf.append((gid, tb))
                added = True
                if len(buf) >= args.heldout_windows:
                    break
            if len(buf) >= args.heldout_windows:
                break
        out_p = args.heldout_dir / f"heldout_{name}.tokens"
        write_history_shard(out_p, vocab, win_len, buf)
        heldout_summary[name] = {"path": str(out_p), "windows": len(buf), "transitions": len(buf) * (win_len - 1)}

    # 2. Build extra disjoint training shards from remaining OpenMath + Nemotron + TinyStories
    train_iters = [
        iter_nemotron(args.raw_dir / "nemotron_lean_120m.jsonl"),
        iter_openmath(args.raw_dir / "openmath_cot.jsonl"),
        iter_tinystories(args.tinystories),
    ]
    shard_idx = 9
    end_idx = 9 + args.max_extra_shards - 1
    buf: list[tuple[int, bytes]] = []
    extra_shards = []
    active = [iter(x) for x in train_iters]
    while active and shard_idx <= end_idx:
        next_active = []
        for it in active:
            try:
                text = next(it)
            except StopIteration:
                continue
            next_active.append(it)
            gid += 1
            ids = sp.encode(text, out_type=int)
            for off in range(0, len(ids) - win_len + 1, win_len):
                tb = struct.pack(f"<{win_len}H", *ids[off : off + win_len])
                if tb in seen:
                    continue
                seen.add(tb)
                buf.append((gid, tb))
                if len(buf) >= args.shard_windows:
                    out_p = args.extra_shards_dir / f"shard_{shard_idx:02d}.tokens"
                    write_history_shard(out_p, vocab, win_len, buf)
                    extra_shards.append({"shard": shard_idx, "path": str(out_p), "windows": len(buf), "transitions": len(buf) * (win_len - 1)})
                    buf.clear()
                    shard_idx += 1
                    if shard_idx > end_idx:
                        break
            if shard_idx > end_idx:
                break
        active = next_active

    print(json.dumps({"heldouts": heldout_summary, "extra_shards": len(extra_shards),
                      "extra_transitions": sum(s["transitions"] for s in extra_shards)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
