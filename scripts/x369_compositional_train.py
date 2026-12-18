#!/usr/bin/env python3
"""Compositional RX 580 trainer:
1. Optimizes structured_model.bin (rc_route[1..3], rsite1, f0..f5, t0..t2) directly against
   compositional QuotientCode + Q/A accuracy (no linear TaskModel proxy).
2. Runs multi-epoch GPU ResidentQuotientTrain (x369_ternary_quotient_train.comp) over
   the compositional fibre_table.bin and evaluates 5-domain held-outs + Answer:/Repair:.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np


def open_history_tokens(path: Path):
    with path.open("rb") as f:
        hdr = f.readline().decode("ascii").strip().split()
        hdr_len = f.tell()
    vocab, total_win, win_len = int(hdr[1]), int(hdr[2]), int(hdr[3])
    row_dt = np.dtype([("meta", "<u4"), ("tokens", "<u2", (win_len,))])
    mm = np.memmap(path, dtype=row_dt, mode="r", offset=hdr_len, shape=(total_win,))
    return vocab, total_win, win_len, mm


def make_candidate_models(rng: np.random.Generator, count: int, lex_w: int = 7, vocab: int = 2048, experts: int = 4) -> np.ndarray:
    models = np.zeros((count, 64), dtype=np.uint32)
    for m in range(count):
        models[m, 0] = 384
        models[m, 1] = lex_w
        models[m, 2] = vocab
        models[m, 3] = experts
        models[m, 4] = 0
        models[m, 5] = m % lex_w if m < lex_w else int(rng.integers(0, lex_w))
        for e in range(experts):
            eb = 6 + e * 10
            if e == 0:
                trits = np.array([1, 0, 0, 0, 0, 0, 0, 1], dtype=np.int32)
                if m > 0:
                    trits[3:6] = rng.integers(-1, 2, size=3, dtype=np.int32)
            else:
                trits = rng.integers(-1, 2, size=8, dtype=np.int32)
            models[m, eb:eb + 8] = trits.view(np.uint32)
            models[m, eb + 8] = np.int32(1 if m == 0 else int(rng.choice([-1, 1]))).view(np.uint32)
        models[m, 42] = np.int32(1).view(np.uint32)
        for e in range(1, experts):
            models[m, 42 + e] = np.int32(rng.choice([-1, 1]) if m > 0 else 1).view(np.uint32)
        models[m, 47] = np.int32(1).view(np.uint32)
        for d in range(lex_w):
            models[m, 48 + d] = d
    return models


def apply_ternary_grads(table_u32: np.ndarray, table_cap_u32: int, grad_acc: np.ndarray) -> int:
    num_mats = int(grad_acc.shape[0])
    updated = 0
    for m_idx in range(num_mats):
        off = table_cap_u32 + m_idx * 36 + 4
        if off + 32 > int(table_u32.shape[0]):
            break
        g = grad_acc[m_idx]
        for w_idx in range(32):
            word = 0
            for k in range(16):
                gv = int(g[w_idx * 16 + k])
                code = 1 if gv > 1 else (2 if gv < -1 else 0)
                word |= (code << (k * 2))
            if int(table_u32[off + w_idx]) != word:
                updated += 1
            table_u32[off + w_idx] = word
    return updated


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--state-dir", type=Path, required=True)
    ap.add_argument("--shards-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--base-tokens", type=Path, default=None)
    ap.add_argument("--dev-tokens", type=Path, required=True)
    ap.add_argument("--qa-tokens", type=Path, required=True)
    ap.add_argument("--heldouts-dir", type=Path, required=True)
    ap.add_argument("--model-bin", type=Path, default=None)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--bank-models", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--train-windows-per-epoch", type=int, default=8192)
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    ap.add_argument("--optimize-residual", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, str(a.core))
    from gpu_dashi_h4_resident import ResidentFibreReadout, ResidentQuotientTrain, ResidentStructuredStates
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles

    a.output.mkdir(parents=True, exist_ok=True)
    handles = create_vulkan_handles(VulkanDispatchConfig(
        device_index=a.device_index, memory_mode="device_local",
        expected_pci_bdf=a.expected_pci_bdf, queue_policy="graphics_compute_required",
    ))

    tbl_bytes = (a.state_dir / "fibre_table.bin").read_bytes()
    tbl_mask = int.from_bytes(tbl_bytes[:4], "little")
    tbl_fb = int.from_bytes(tbl_bytes[4:8], "little")
    tbl_u32 = np.frombuffer(tbl_bytes, dtype="<u4", offset=8).copy()
    table_cap_u32 = (tbl_mask + 1) * 4
    num_mats = (int(tbl_u32.shape[0]) - table_cap_u32) // 36

    _, dev_win, dev_wlen, dev_mm = open_history_tokens(a.dev_tokens)
    _, qa_win, _, qa_mm = open_history_tokens(a.qa_tokens)
    dev_toks = dev_mm["tokens"][:dev_win].astype(np.uint32)
    dev_tgts = dev_mm["tokens"][:dev_win, 1:].reshape(-1).astype(np.uint32)
    qa_toks = qa_mm["tokens"][:qa_win].astype(np.uint32)
    qa_tgts = qa_mm["tokens"][:qa_win, 1:].reshape(-1).astype(np.uint32)

    # Step 1: Use provided model-bin (matching fibre_table.bin) or optimize candidate models
    t0 = time.perf_counter()
    rf = ResidentFibreReadout(handles, max_rows=max(dev_tgts.size, qa_tgts.size),
                              table_u32_len=max(1 << 23, int(tbl_u32.shape[0])),
                              workspace_limit=max(256 << 20, int(tbl_u32.shape[0]) * 10 + (32 << 20)))
    if a.model_bin is not None and a.model_bin.exists():
        best_idx = 0
        best_model = np.frombuffer(a.model_bin.read_bytes(), dtype="<u4").copy()
        if a.optimize_residual:
            rs = ResidentStructuredStates(handles, win_len=dev_wlen, max_batch_windows=max(dev_win, qa_win), workspace_limit=256 << 20)
            def eval_model_score(m_u32: np.ndarray) -> int:
                d_st_c, _ = rs.export_states(dev_toks, m_u32)
                d_r = rf.eval_table(d_st_c, dev_tgts, tbl_u32, tbl_mask, tbl_fb, domain_id=0)
                q_st_c, _ = rs.export_states(qa_toks, m_u32)
                q_r = rf.eval_table(q_st_c, qa_tgts, tbl_u32, tbl_mask, tbl_fb, domain_id=5)
                return int(d_r["exact_tokens"]) + int(q_r["exact_tokens"])
            best_score = eval_model_score(best_model)
            # Coordinate ascent over rsite1 (0..6) and rc_route[1..3] (-1, 0, +1) + expert 1..3 t0..t2
            for rs1 in range(7):
                cand = best_model.copy()
                cand[5] = rs1
                sc = eval_model_score(cand)
                if sc > best_score:
                    best_score, best_model = sc, cand
            for r1 in (-1, 1):
                for r2 in (-1, 1):
                    for r3 in (-1, 1):
                        cand = best_model.copy()
                        cand[43] = np.int32(r1).view(np.uint32)
                        cand[44] = np.int32(r2).view(np.uint32)
                        cand[45] = np.int32(r3).view(np.uint32)
                        sc = eval_model_score(cand)
                        if sc > best_score:
                            best_score, best_model = sc, cand
            for e in (1, 2, 3):
                eb = 6 + e * 10
                for off_idx in (6, 7, 8):
                    for val in (-1, 0, 1):
                        cand = best_model.copy()
                        cand[eb + off_idx] = np.int32(val).view(np.uint32)
                        sc = eval_model_score(cand)
                        if sc > best_score:
                            best_score, best_model = sc, cand
            rs.close()
        model_opt_s = time.perf_counter() - t0
    else:
        rng = np.random.default_rng(1369)
        cands = make_candidate_models(rng, a.bank_models)
        rs = ResidentStructuredStates(handles, win_len=dev_wlen, max_batch_windows=max(dev_win, qa_win), workspace_limit=256 << 20)
        best_idx = 0
        best_score = -1
        for idx in range(a.bank_models):
            m = cands[idx]
            d_st, _ = rs.export_states(dev_toks, m)
            d_res = rf.eval_table(d_st, dev_tgts, tbl_u32, tbl_mask, tbl_fb, domain_id=0)
            q_st, _ = rs.export_states(qa_toks, m)
            q_res = rf.eval_table(q_st, qa_tgts, tbl_u32, tbl_mask, tbl_fb, domain_id=5)
            score = int(d_res["exact_tokens"]) + int(q_res["exact_tokens"])
            if score > best_score:
                best_score = score
                best_idx = idx
        best_model = cands[best_idx]
        rs.close()
        model_opt_s = time.perf_counter() - t0
    model_path = a.output / "structured_model.bin"
    model_path.write_bytes(best_model.tobytes())

    # Step 2: Multi-epoch GPU-resident training (no per-batch D2H grad readback or Python loop)
    qt = ResidentQuotientTrain(handles, max_rows=2048 * (dev_wlen - 1),
                               table_u32_len=max(1 << 23, int(tbl_u32.shape[0])),
                               max_mats=max(1, num_mats),
                               workspace_limit=max(512 << 20, int(tbl_u32.shape[0]) * 10 + num_mats * 2048 + (64 << 20)))
    rs_tr = ResidentStructuredStates(handles, win_len=dev_wlen, max_batch_windows=2048, workspace_limit=256 << 20)

    shard_paths = []
    if a.base_tokens is not None and a.base_tokens.exists():
        shard_paths.append(a.base_tokens)
    for sd in a.shards_dir:
        shard_paths.extend(sorted(sd.glob("*.tokens")))

    t_train0 = time.perf_counter()
    trained_transitions = 0
    gpu_train_ms = 0.0
    qt.upload_table(tbl_u32)
    # Vectorized seed of grad_buf from 44M-base weights (old_w * 4) so Epoch 1 refines rather than resets
    if num_mats > 0:
        w_words = tbl_u32[table_cap_u32:table_cap_u32 + num_mats * 36].reshape(num_mats, 36)[:, 4:36]
        shifts = np.arange(0, 32, 2, dtype=np.uint32)[None, None, :]
        codes = (w_words[:, :, None] >> shifts) & np.uint32(3)
        seed_g = np.where(codes == 1, 4, np.where(codes == 2, -4, 0)).astype(np.int32).reshape(-1)
        qt.upload_grads(seed_g)
    else:
        qt.zero_grads(num_mats)
    for ep in range(a.epochs):
        rem_win = a.train_windows_per_epoch
        for sp_path in shard_paths:
            if rem_win <= 0:
                break
            _, s_win, _, s_mm = open_history_tokens(sp_path)
            off = (ep * 2048) % max(1, s_win)
            take = min(max(0, s_win - off), rem_win, 2048)
            if take == 0:
                off = 0
                take = min(s_win, rem_win, 2048)
            toks_b = s_mm["tokens"][off:off + take].astype(np.uint32)
            tgts_b = s_mm["tokens"][off:off + take, 1:].reshape(-1).astype(np.uint32)
            did = int(s_mm["meta"][0] >> 24)
            st_b, _ = rs_tr.export_states(toks_b, best_model)
            ms_q = qt.train_batch_resident(st_b, tgts_b, tbl_mask, table_cap_u32, domain_id=did)
            gpu_train_ms += ms_q
            trained_transitions += int(tgts_b.size)
            rem_win -= take
        gpu_train_ms += qt.apply_epoch(num_mats, table_cap_u32, thresh=4)
    tbl_u32, dl_ms = qt.download_table(int(tbl_u32.shape[0]))
    gpu_train_ms += dl_ms
    train_s = time.perf_counter() - t_train0

    # Evaluate dev + qa for steering_guide.json & tag=6u Residual steering before saving
    rs_ev = ResidentStructuredStates(handles, win_len=dev_wlen, max_batch_windows=512, workspace_limit=256 << 20)
    d_st, _ = rs_ev.export_states(dev_toks, best_model)
    from x369_steering_guide import apply_residual_steering_and_emit_guide
    _, qa_w, _, qa_mm = open_history_tokens(a.qa_tokens)
    qa_take = min(128, qa_w)
    qa_toks_s = qa_mm["tokens"][:qa_take].astype(np.uint32)
    qa_tgts_s = qa_mm["tokens"][:qa_take, 1:].reshape(-1).astype(np.uint32)
    qa_st_s, _ = rs_ev.export_states(qa_toks_s, best_model)
    vocab_path = Path(__file__).resolve().parent.parent / "vocab" / "e8_morpheme_.vocab"
    steer_report = apply_residual_steering_and_emit_guide(
        tbl_u32, tbl_mask,
        [("dev", 0, d_st, dev_toks, dev_tgts), ("heldout_qa_denoise", 5, qa_st_s, qa_toks_s, qa_tgts_s)],
        vocab_path, a.output / "steering_guide.json",
    )

    # Save trained + steered table
    trained_tbl_path = a.output / "fibre_table.bin"
    with trained_tbl_path.open("wb") as f:
        f.write(tbl_mask.to_bytes(4, "little"))
        f.write(tbl_fb.to_bytes(4, "little"))
        f.write(tbl_u32.tobytes())

    # Evaluate dev + 5 heldouts
    dev_res = rf.eval_table(d_st, dev_tgts, tbl_u32, tbl_mask, tbl_fb, domain_id=0)
    DOMAIN_IDS = {"heldout_agda": 1, "heldout_lean": 2, "heldout_openmath": 3, "heldout_tinystories": 4, "heldout_qa_denoise": 5, "heldout_trade": 6}
    heldouts = {}
    for hp in sorted(a.heldouts_dir.glob("heldout_*.tokens")):
        _, h_win, _, h_mm = open_history_tokens(hp)
        h_st, _ = rs_ev.export_states(h_mm["tokens"][:h_win].astype(np.uint32), best_model)
        h_tgt = h_mm["tokens"][:h_win, 1:].reshape(-1).astype(np.uint32)
        did = DOMAIN_IDS.get(hp.stem, 0)
        hr = rf.eval_table(h_st, h_tgt, tbl_u32, tbl_mask, tbl_fb, domain_id=did)
        heldouts[hp.stem] = {
            "tokens": hr["tokens"],
            "exact_tokens": hr["exact_tokens"],
            "exact_pct": round(100.0 * hr["exact_tokens"] / max(1, hr["tokens"]), 4),
        }

    rs_ev.close()
    rs_tr.close()
    qt.close()
    rf.close()
    handles.close()

    summary = {
        "schema": "x369.compositional-train.v1",
        "best_model_idx": best_idx,
        "best_model_rsite1": int(best_model[5]),
        "best_model_rc_route": [int(best_model[42 + i].view(np.int32)) for i in range(4)],
        "model_opt_seconds": model_opt_s,
        "epochs": a.epochs,
        "num_mats": num_mats,
        "trained_transitions": trained_transitions,
        "gpu_train_ms": gpu_train_ms,
        "gpu_train_tok_per_s": (trained_transitions / (gpu_train_ms / 1000.0)) if gpu_train_ms > 0 else 0.0,
        "train_wall_seconds": train_s,
        "dev_exact": dev_res["exact_tokens"],
        "dev_total": dev_res["tokens"],
        "dev_exact_pct": round(100.0 * dev_res["exact_tokens"] / max(1, dev_res["tokens"]), 4),
        "steering_guide": {
            "residual_steered_fixed": steer_report["residual_steered_fixed"],
            "tag6_entries_inserted": steer_report["tag6_entries_inserted"],
            "keep_damaged_total": steer_report["keep_damaged_total"],
            "mean_l0_neurons": steer_report["mean_l0_neurons"],
        },
        "domain_heldouts": heldouts,
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
