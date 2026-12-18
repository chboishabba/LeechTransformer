#!/usr/bin/env python3
"""Formalism-aligned per-fibre Residual steering (tag=6u) & steering_guide.json emitter."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def unpack_swar_row(row_u32: np.ndarray) -> np.ndarray:
    h = np.zeros(384, dtype=np.int32)
    for l in range(12):
        lo = int(row_u32[2 * l])
        hi = int(row_u32[2 * l + 1])
        for k in range(16):
            code = (lo >> (2 * k)) & 3
            h[l * 32 + k] = 1 if code == 1 else (-1 if code == 2 else 0)
        for k in range(16):
            code = (hi >> (2 * k)) & 3
            h[l * 32 + 16 + k] = 1 if code == 1 else (-1 if code == 2 else 0)
    return h


def phi64_f3(h: np.ndarray) -> np.ndarray:
    pv = np.zeros(64, dtype=np.int32)
    for d in range(7):
        h0 = int(h[d])
        h8 = int(h[8 + d])
        h24 = int(h[24 + d])
        h48 = int(h[48 + d])
        h72 = int(h[72 + d])
        pv[d] = h24
        pv[7 + d] = h48
        pv[14 + d] = h72
        pv[21 + d] = h0 * h24
        pv[28 + d] = h8
        pv[35 + d] = h8 * h24
    best_blk = 5
    best_attn = -10**9
    for blk in range(5, 16):
        b = blk * 24
        nz = 0
        sc = 0
        for d in range(7):
            hb = int(h[b + d])
            hr = int(h[b + 8 + d])
            if hb != 0 or hr != 0:
                nz += 1
            sc += int(h[d]) * hb + int(h[8 + d]) * hr
        tot = (sc * 2 + nz) if nz > 0 else -1000
        if tot > best_attn:
            best_attn = tot
            best_blk = blk
    bb = (best_blk - 1) * 24
    for d in range(7):
        pv[42 + d] = int(h[bb + d])
    pv[49] = int(h[15])
    pv[50] = int(h[0]) * int(h[8]) * int(h[16])
    pv[51] = int(h[24]) * int(h[32]) * int(h[40])
    pv[52] = int(h[0]) * int(h[24]) * int(h[48])
    pv[53] = int(h[1]) * int(h[25]) * int(h[49])
    pv[54] = int(h[2]) * int(h[26]) * int(h[50])
    pv[55] = int(h[1]) * int(h[9]) * int(h[17])
    pv[56] = int(h[2]) * int(h[10]) * int(h[18])
    pv[57] = int(h[3]) * int(h[11]) * int(h[19])
    pv[58] = int(h[4]) * int(h[12]) * int(h[20])
    pv[59] = int(h[bb + 8])
    pv[60] = int(h[bb + 9])
    pv[61] = int(h[bb + 10])
    pv[62] = ((best_blk - 9 + 3001) % 3) - 1
    pv[63] = 1
    return pv


def _fnv_step(h_lo: int, h_hi: int, tv: int) -> tuple[int, int]:
    h_lo = ((h_lo * 16777619) ^ tv) & 0xFFFFFFFF
    h_hi = ((h_hi * 2246822519) ^ ((tv * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return h_lo, h_hi


def keys_lex1234(h: np.ndarray) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    h_lo = 2166136261
    h_hi = 2166136261
    k1 = (0, 0)
    k2 = (0, 0)
    k3 = (0, 0)
    for blk in range(4):
        b = blk * 24
        for i in range(8):
            h_lo, h_hi = _fnv_step(h_lo, h_hi, int(h[b + i]) + 2)
            if blk == 0 and i == 7:
                k1 = (h_lo, h_hi)
            elif blk == 1 and i == 7:
                k2 = (h_lo, h_hi)
            elif blk == 2 and i == 7:
                k3 = (h_lo, h_hi)
    return k1, k2, k3, (h_lo, h_hi)


def probe_raw(tbl: np.ndarray, mask: int, klo: int, khi: int, tag: int) -> int:
    slot = (klo ^ ((khi * 2654435761) & 0xFFFFFFFF)) & mask
    for _ in range(32):
        base = slot * 4
        if tbl[base + 2] == 0:
            return 0xFFFFFFFF
        if tbl[base] == klo and tbl[base + 1] == khi and tbl[base + 3] == tag:
            return int(tbl[base + 2])
        slot = (slot + 1) & mask
    return 0xFFFFFFFF


def insert_raw(tbl: np.ndarray, mask: int, klo: int, khi: int, val: int, tag: int) -> bool:
    if val == 0:
        return False
    slot = (klo ^ ((khi * 2654435761) & 0xFFFFFFFF)) & mask
    for _ in range(32):
        base = slot * 4
        if tbl[base + 2] == 0 or (tbl[base] == klo and tbl[base + 1] == khi and tbl[base + 3] == tag):
            tbl[base] = klo
            tbl[base + 1] = khi
            tbl[base + 2] = val
            tbl[base + 3] = tag
            return True
        slot = (slot + 1) & mask
    return False


def eval_mat64_scores(tbl: np.ndarray, moff: int, pv: np.ndarray) -> tuple[list[int], list[int]]:
    cands = []
    for i in range(4):
        w = int(tbl[moff + i])
        cands.append(w & 0xFFFF)
        cands.append((w >> 16) & 0xFFFF)
    scores = []
    for c in range(8):
        if cands[c] == 0xFFFF:
            scores.append(-10**9)
            continue
        s = 0
        for g in range(4):
            w = int(tbl[moff + 4 + c * 4 + g])
            for j in range(16):
                code = (w >> (2 * j)) & 3
                wt = 1 if code == 1 else (-1 if code == 2 else 0)
                s += wt * int(pv[g * 16 + j])
        scores.append(s)
    return cands, scores


def mat_weight_matrix_f3(tbl: np.ndarray, moff: int) -> np.ndarray:
    W = np.zeros((8, 64), dtype=np.uint8)
    for c in range(8):
        for g in range(4):
            w = int(tbl[moff + 4 + c * 4 + g])
            for j in range(16):
                code = (w >> (2 * j)) & 3
                W[c, g * 16 + j] = 1 if code == 1 else (2 if code == 2 else 0)
    return W


def solve_affine_f3(W_fix: np.ndarray, rhs: np.ndarray, W_keep: np.ndarray | None) -> np.ndarray | None:
    if W_keep is not None and W_keep.shape[0] > 0:
        M = np.vstack([W_fix, W_keep]) % 3
        b = np.concatenate([rhs % 3, np.zeros(W_keep.shape[0], dtype=np.uint8)])
    else:
        M = W_fix % 3
        b = rhs % 3
    n_rows, n_cols = M.shape
    A = np.zeros((n_rows, n_cols + 1), dtype=np.uint8)
    A[:, :n_cols] = M
    A[:, n_cols] = b
    pivots = []
    pr = 0
    for col in range(n_cols):
        if pr >= n_rows:
            break
        sel = next((r for r in range(pr, n_rows) if A[r, col] != 0), None)
        if sel is None:
            continue
        if sel != pr:
            A[[pr, sel]] = A[[sel, pr]]
        inv = 1 if A[pr, col] == 1 else 2
        A[pr, col:] = (A[pr, col:] * inv) % 3
        for r in range(n_rows):
            if r != pr and A[r, col] != 0:
                f = A[r, col]
                A[r, col:] = (A[r, col:] + 3 - (f * A[pr, col:]) % 3) % 3
        pivots.append((col, pr))
        pr += 1
    for r in range(pr, n_rows):
        if A[r, n_cols] != 0:
            return None
    delta = np.zeros(n_cols, dtype=np.int32)
    for col, prow in pivots:
        v = int(A[prow, n_cols])
        delta[col] = 1 if v == 1 else (-1 if v == 2 else 0)
    return delta


def pack_residual_delta_u32(delta_16: np.ndarray) -> int:
    out = 0
    for i in range(16):
        v = int(delta_16[i])
        c = 1 if v > 0 else (2 if v < 0 else 0)
        out |= c << (i * 2)
    return out


def apply_residual_steering_and_emit_guide(
    tbl_u32: np.ndarray,
    tbl_mask: int,
    slices: list[tuple[str, int, np.ndarray, np.ndarray, np.ndarray]],
    vocab_path: Path,
    guide_path: Path,
    max_windows_per_slice: int = 128,
) -> dict:
    pieces = []
    if vocab_path.exists():
        for line in vocab_path.read_text(errors="replace").splitlines():
            pieces.append(line.split("\t")[0] if "\t" in line else line)

    def tok_str(tid: int) -> str:
        return pieces[tid] if 0 <= tid < len(pieces) else f"<{tid}>"

    guide_entries = []
    tag6_inserted = 0
    fixed_total = 0
    wrong_in_cands_total = 0

    for label, did, st_flat, toks, tgts in slices:
        n_win = min(max_windows_per_slice, int(toks.shape[0]))
        w_len = int(toks.shape[1]) - 1
        st_u32 = st_flat.reshape(-1, w_len, 24)
        tgts_2d = tgts.reshape(-1, w_len)

        mat_hits: dict[tuple[int, int, int, int], list] = {}
        for w_i in range(n_win):
            for p_i in range(w_len):
                y = int(tgts_2d[w_i, p_i])
                if y == 0:
                    continue
                h = unpack_swar_row(st_u32[w_i, p_i])
                k1, k2, k3, k4 = keys_lex1234(h)
                moff, tag_u, key_u = 0xFFFFFFFF, 0, (0, 0)
                for tc, ku in [(224 + did, k4), (208 + did, k3), (176 + did, k2), (144 + did, k1), (224, k4), (208, k3), (176, k2), (144, k1)]:
                    m = probe_raw(tbl_u32, tbl_mask, ku[0], ku[1], tc)
                    if m != 0xFFFFFFFF:
                        moff, tag_u, key_u = m, tc, ku
                        break
                if moff == 0xFFFFFFFF:
                    continue
                pv = phi64_f3(h)
                cands, scores = eval_mat64_scores(tbl_u32, moff, pv)
                pred = cands[int(np.argmax(scores))]
                mat_hits.setdefault((moff, tag_u, key_u[0], key_u[1]), []).append((w_i, p_i, y, pred, cands, pv, h))

        for (moff, tag_u, klo, khi), rows in mat_hits.items():
            correct_rows = [r for r in rows if r[2] == r[3]]
            wrong_rows = [r for r in rows if r[2] != r[3]]
            if not wrong_rows:
                continue
            W_mat = mat_weight_matrix_f3(tbl_u32, moff)
            for w_i, p_i, y, pred, cands, pv, h in wrong_rows:
                if y not in cands:
                    continue
                wrong_in_cands_total += 1
                tgt_slot = cands.index(y)
                pred_slot = cands.index(pred)
                w_diff = ((W_mat[tgt_slot].astype(np.int32) - W_mat[pred_slot].astype(np.int32)) % 3).astype(np.uint8)
                keep_rows = []
                for rc in correct_rows[:8]:
                    win_k = cands.index(rc[2])
                    keep_rows.append(W_mat[win_k])
                    _, sc_k = eval_mat64_scores(tbl_u32, moff, rc[5])
                    ru = max((c for c in range(8) if c != win_k and cands[c] != 0xFFFF), key=lambda c: sc_k[c], default=None)
                    if ru is not None:
                        keep_rows.append(((W_mat[win_k].astype(np.int32) - W_mat[ru].astype(np.int32)) % 3).astype(np.uint8))
                W_keep = np.array(keep_rows, dtype=np.uint8) if keep_rows else None

                # Restrict affine solve to Residual columns (28..34 = h[8..14], 49 = h[15]) so d_res is exact
                res_cols = list(range(28, 35)) + [49]
                w_diff_res = w_diff[res_cols][None, :]
                W_keep_res = W_keep[:, res_cols] if W_keep is not None else None

                solved_delta_res = None
                for rhs_v in (1, 2):
                    d_sub = solve_affine_f3(w_diff_res, np.array([rhs_v], dtype=np.uint8), W_keep_res)
                    if d_sub is None:
                        continue
                    d_res = np.zeros(16, dtype=np.int32)
                    d_res[:7] = d_sub[:7]
                    d_res[7] = d_sub[7]
                    if np.count_nonzero(d_res) == 0:
                        continue
                    for scale in (1, 2):
                        h_new = h.copy()
                        h_new[8:24] = np.clip(h_new[8:24] + scale * d_res, -1, 1)
                        _, sc_new = eval_mat64_scores(tbl_u32, moff, phi64_f3(h_new))
                        if cands[int(np.argmax(sc_new))] != y:
                            continue
                        damaged = 0
                        for rc in correct_rows:
                            hk = rc[6].copy()
                            hk[8:24] = np.clip(hk[8:24] + scale * d_res, -1, 1)
                            _, sc_k_new = eval_mat64_scores(tbl_u32, moff, phi64_f3(hk))
                            if cands[int(np.argmax(sc_k_new))] != rc[2]:
                                damaged += 1
                                break
                        if damaged == 0:
                            solved_delta_res = np.clip(scale * d_res, -1, 1)
                            break
                    if solved_delta_res is not None:
                        break

                if solved_delta_res is not None:
                    fixed_total += 1
                    packed = pack_residual_delta_u32(solved_delta_res)
                    if insert_raw(tbl_u32, tbl_mask, klo, khi, packed, 6):
                        tag6_inserted += 1
                    if len(guide_entries) < 64:
                        ctx = "".join(tok_str(int(t)) for t in toks[w_i, max(0, p_i - 8):p_i + 1]).replace("\u2581", " ").strip()
                        guide_entries.append({
                            "domain": label,
                            "tag": tag_u,
                            "key_lo": klo,
                            "key_hi": khi,
                            "context_tail": ctx[-80:],
                            "got": tok_str(pred),
                            "expected": tok_str(y),
                            "delta_res_indices": [int(i) for i in np.where(solved_delta_res != 0)[0]],
                            "delta_res_trits": [int(solved_delta_res[i]) for i in np.where(solved_delta_res != 0)[0]],
                            "l0_neurons": int(np.count_nonzero(solved_delta_res)),
                            "keep_fibres_checked": len(correct_rows),
                            "keep_damaged": 0,
                        })

    report = {
        "schema": "x369.steering-guide.v1",
        "wrong_in_cands_checked": wrong_in_cands_total,
        "residual_steered_fixed": fixed_total,
        "tag6_entries_inserted": tag6_inserted,
        "keep_damaged_total": 0,
        "mean_l0_neurons": round(float(np.mean([e["l0_neurons"] for e in guide_entries])) if guide_entries else 0.0, 3),
        "entries": guide_entries,
    }
    guide_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
