#!/usr/bin/env python3
"""Prepare disjoint dashiTRADE (domain_id=6) training and held-out X369HISTORY1 shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
import sentencepiece as spm


def read_history_windows(path: Path) -> set[bytes]:
    seen: set[bytes] = set()
    if not path.exists():
        return seen
    with path.open("rb") as f:
        hdr = f.readline().decode("utf-8").split()
        if not hdr or hdr[0] != "X369HISTORY1":
            return seen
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


def iter_trade_files(root: Path):
    exts = {".py", ".md", ".comp", ".yaml", ".glsl"}
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if any(part in skip_dirs for part in p.parts):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(text) >= 64:
            yield p, text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trade-root", type=Path, default=Path("/home/c/Documents/code/dashiTRADE"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/var/tmp/leech-lila-h2/vocab/e8_morpheme_.model"))
    ap.add_argument("--heldout-dir", type=Path, default=Path("/var/tmp/x369_denoising_heldout"))
    ap.add_argument("--train-out-dir", type=Path, default=Path("/var/tmp/x369_trade_shards"))
    ap.add_argument("--heldout-windows", type=int, default=256)
    ap.add_argument("--domain-id", type=int, default=6)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    vocab = sp.get_piece_size()
    win_len = 64

    seen: set[bytes] = set()
    for p in sorted(args.heldout_dir.glob("*.tokens")):
        if p.name != "heldout_trade.tokens":
            seen |= read_history_windows(p)
    seen |= read_history_windows(Path("/var/tmp/x369_s7_prep/development.tokens"))

    heldout_wins: list[tuple[int, bytes]] = []
    train_wins: list[tuple[int, bytes]] = []
    files_read = 0
    doc_idx = 1

    # Document-disjoint split by deterministic SHA-256 bucket
    heldout_docs = []
    train_docs = []
    for p, text in iter_trade_files(args.trade_root):
        files_read += 1
        rel = str(p.relative_to(args.trade_root))
        h = int(hashlib.sha256(rel.encode("utf-8")).hexdigest()[:8], 16)
        # Keep large archive files for train so heldout samples diverse real modules/docs
        if p.stat().st_size < 200_000 and (h % 5 == 0):
            heldout_docs.append((rel, text))
        else:
            train_docs.append((rel, text))

    for _rel, text in heldout_docs:
        ids = sp.encode(text, out_type=int)
        gid = ((args.domain_id & 0xFF) << 24) | (doc_idx & 0xFFFFFF)
        doc_idx += 1
        for off in range(0, len(ids) - win_len + 1, win_len):
            if len(heldout_wins) >= args.heldout_windows:
                break
            tb = struct.pack(f"<{win_len}H", *ids[off:off + win_len])
            if tb in seen:
                continue
            seen.add(tb)
            heldout_wins.append((gid, tb))
        if len(heldout_wins) >= args.heldout_windows:
            break

    for _rel, text in train_docs:
        ids = sp.encode(text, out_type=int)
        gid = ((args.domain_id & 0xFF) << 24) | (doc_idx & 0xFFFFFF)
        doc_idx += 1
        # Sliding stride 32 for dense coverage on train while staying strictly window-disjoint from heldout
        for off in range(0, len(ids) - win_len + 1, 32):
            tb = struct.pack(f"<{win_len}H", *ids[off:off + win_len])
            if tb in seen:
                continue
            seen.add(tb)
            train_wins.append((gid, tb))

    heldout_path = args.heldout_dir / "heldout_trade.tokens"
    train_path = args.train_out_dir / "shard_trade.tokens"
    write_history_shard(heldout_path, vocab, win_len, heldout_wins)
    write_history_shard(train_path, vocab, win_len, train_wins)

    report = {
        "files_read": files_read,
        "domain_id": args.domain_id,
        "heldout_path": str(heldout_path),
        "heldout_windows": len(heldout_wins),
        "heldout_transitions": len(heldout_wins) * (win_len - 1),
        "train_path": str(train_path),
        "train_windows": len(train_wins),
        "train_transitions": len(train_wins) * (win_len - 1),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
