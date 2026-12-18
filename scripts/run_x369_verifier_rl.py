#!/usr/bin/env python3
"""Closed-loop Lean 4.28 verifier RL with ResidentFibrePredict + Tag-7 CorrectionSubsystem overrides."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np


def keys_u32_k16(h_words_u32: np.ndarray) -> tuple[int, int]:
    """Compute exact k16 (all 16 blocks x 24 sites = 384 sites) key matching x369_ternary_fibre_readout.comp."""
    h_lo = 2166136261
    h_hi = 2166136261
    for site in range(384):
        w = h_words_u32[site // 32]
        bit = 1 << (site % 32)
        wx = int(w[0])
        wy = int(w[1])
        trit = 0 if (wx & bit) == 0 else (1 if (wy & bit) != 0 else -1)
        tv = trit + 2
        h_lo = ((h_lo * 16777619) ^ tv) & 0xFFFFFFFF
        h_hi = ((h_hi * 2246822519) ^ ((tv * 2654435761) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return h_lo, h_hi


def check_lean_stdin(lean_runner: Path, code: str, timeout_s: float = 15.0) -> tuple[bool, str]:
    try:
        res = subprocess.run(
            [str(lean_runner), "--stdin"],
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        out = (res.stdout or "") + (res.stderr or "")
        ok = res.returncode == 0 and "declaration uses 'sorry'" not in out and "error:" not in out
        return ok, out[:200]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def gpu_generate_batch(rs, fp, prompts: list[list[int]], best_model: np.ndarray, steps: int, win_len: int) -> tuple[list[list[int]], np.ndarray]:
    n = len(prompts)
    seq = np.zeros((n, win_len), dtype=np.uint32)
    lens = [min(len(p), win_len) for p in prompts]
    for i, p in enumerate(prompts):
        L = lens[i]
        seq[i, :L] = np.array(p[-L:], dtype=np.uint32)

    first_states = np.zeros((n, 12, 2), dtype=np.uint32)
    out_toks = [[] for _ in range(n)]
    cur_pos = [L - 1 for L in lens]

    for t in range(steps):
        st, _ = rs.export_states(seq, best_model)
        st = st.reshape(n, win_len - 1, 12, 2)
        step_st = np.zeros((n, 12, 2), dtype=np.uint32)
        for i in range(n):
            idx = min(cur_pos[i], win_len - 2)
            step_st[i] = st[i, idx]
        if t == 0:
            first_states[:] = step_st
        preds, _ = fp.predict_rows(step_st, n)
        for i in range(n):
            tok = int(preds[i]) & 0xFFFF
            out_toks[i].append(tok)
            if cur_pos[i] + 1 < win_len:
                seq[i, cur_pos[i] + 1] = tok
                cur_pos[i] += 1
            else:
                seq[i, :-1] = seq[i, 1:]
                seq[i, -1] = tok
    return out_toks, first_states


def sp_batch_encode(model_path: Path, texts: list[str]) -> list[list[int]]:
    code = (
        "import json, sys, sentencepiece as spm; "
        "sp = spm.SentencePieceProcessor(model_file=sys.argv[1]); "
        "print(json.dumps([sp.encode(t, out_type=int) for t in json.load(sys.stdin)]))"
    )
    env = {"PYTHONPATH": "/nix/store/kln2a7wzsn2szgy9ax2qm25z7nnjpflx-python3.14-sentencepiece-0.2.1/lib/python3.14/site-packages"}
    res = subprocess.check_output(["python3", "-c", code, str(model_path)], input=json.dumps(texts), text=True, env=env)
    return json.loads(res)


def sp_batch_decode(model_path: Path, seqs: list[list[int]]) -> list[str]:
    code = (
        "import json, sys, sentencepiece as spm; "
        "sp = spm.SentencePieceProcessor(model_file=sys.argv[1]); "
        "print(json.dumps([sp.decode(s) for s in json.load(sys.stdin)]))"
    )
    env = {"PYTHONPATH": "/nix/store/kln2a7wzsn2szgy9ax2qm25z7nnjpflx-python3.14-sentencepiece-0.2.1/lib/python3.14/site-packages"}
    res = subprocess.check_output(["python3", "-c", code, str(model_path)], input=json.dumps(seqs), text=True, env=env)
    return json.loads(res)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--state-dir", type=Path, required=True)
    ap.add_argument("--model-bin", type=Path, required=True)
    ap.add_argument("--deck", type=Path, default=Path("/var/tmp/x369_lean_rl_deck_verified.json"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/var/tmp/leech-lila-h2/vocab/e8_morpheme_.model"))
    ap.add_argument("--lean-runner", type=Path, default=Path("/home/c/Documents/code/dashi_lean4/scripts/run_lean428_local.sh"))
    ap.add_argument("--output", type=Path, default=Path("/var/tmp/x369_verifier_rl_run"))
    ap.add_argument("--max-lemmas", type=int, default=24)
    ap.add_argument("--gen-steps", type=int, default=16)
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    a = ap.parse_args()

    sys.path.insert(0, str(a.core))
    from gpu_dashi_h4_resident import ResidentFibrePredict, ResidentQuotientTrain, ResidentStructuredStates
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles

    deck = json.loads(a.deck.read_text())[: a.max_lemmas]
    a.output.mkdir(parents=True, exist_ok=True)
    best_model = np.frombuffer(a.model_bin.read_bytes(), dtype="<u4").copy()

    encoded_prefixes = sp_batch_encode(a.tokenizer, [item["prefix"] for item in deck])
    prompts = [ids[-48:] if len(ids) > 48 else ids for ids in encoded_prefixes]
    tactic_seeds = [
        " decide\n",
        " rfl\n",
        " simp\n",
        " omega\n",
        " ring\n",
        " norm_num\n",
        " simp only []\n  decide\n",
        " simp\n  rfl\n",
    ]
    seed_tok_map = dict(zip(tactic_seeds, sp_batch_encode(a.tokenizer, tactic_seeds)))

    tbl_bytes = (a.state_dir / "fibre_table.bin").read_bytes()
    tbl_mask = int.from_bytes(tbl_bytes[:4], "little")
    tbl_fb = int.from_bytes(tbl_bytes[4:8], "little")
    tbl_u32 = np.frombuffer(tbl_bytes, dtype="<u4", offset=8)

    t0 = time.perf_counter()
    handles = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=a.device_index,
            memory_mode="device_local",
            expected_pci_bdf=a.expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )
    win_len = 64
    rs = ResidentStructuredStates(handles, win_len=win_len, max_batch_windows=len(prompts), workspace_limit=128 << 20)
    fp = ResidentFibrePredict(
        handles,
        max_rows=len(prompts),
        table_u32_len=max(1 << 23, int(tbl_u32.shape[0])),
        workspace_limit=max(256 << 20, int(tbl_u32.shape[0]) * 10 + (32 << 20)),
    )
    try:
        fp.upload_table(tbl_u32, tbl_mask, tbl_fb)
        pre_toks, first_states = gpu_generate_batch(rs, fp, prompts, best_model, a.gen_steps, win_len)
        pre_texts = sp_batch_decode(a.tokenizer, pre_toks)

        pre_solved = 0
        overrides: dict[tuple[int, int], int] = {}
        rl_records = []

        for i, item in enumerate(deck):
            cand_text = pre_texts[i].split("\n")[0]
            ok_pre, _ = check_lean_stdin(a.lean_runner, item["prefix"] + " " + cand_text + "\n")
            if ok_pre:
                pre_solved += 1
                rl_records.append({"idx": i, "header": item["header"], "pre_ok": True, "seed": cand_text})
                continue

            found_seed = None
            for seed in tactic_seeds:
                ok_s, _ = check_lean_stdin(a.lean_runner, item["prefix"] + seed)
                if ok_s:
                    found_seed = seed
                    break
            if found_seed is not None:
                seed_ids = seed_tok_map.get(found_seed, [])
                if seed_ids:
                    # Record full multi-step tactic chain transitions (State_t -> tok_t)
                    chain_seq = np.zeros((1, win_len), dtype=np.uint32)
                    p_ids = prompts[i][-win_len:]
                    chain_seq[0, : len(p_ids)] = np.array(p_ids, dtype=np.uint32)
                    cpos = len(p_ids) - 1
                    for tok_t in seed_ids:
                        if cpos + 1 >= win_len:
                            chain_seq[0, :-1] = chain_seq[0, 1:]
                            cpos = win_len - 2
                        st_c, _ = rs.export_states(chain_seq, best_model)
                        st_c = st_c.reshape(1, win_len - 1, 12, 2)
                        klo, khi = keys_u32_k16(st_c[0, min(cpos, win_len - 2)])
                        overrides[(klo, khi)] = tok_t
                        chain_seq[0, cpos + 1] = tok_t
                        cpos += 1
            rl_records.append({
                "idx": i,
                "header": item["header"],
                "pre_ok": False,
                "verified_seed": found_seed,
            })

        # Step A: Trajectory-descending Compositional Quotient + Tag-6 Residual RL (preserving compositional matrices!)
        raw_in = (a.state_dir / "fibre_table.bin").read_bytes()
        tbl_mask_c = int.from_bytes(raw_in[:4], "little")
        tbl_fb_c = int.from_bytes(raw_in[4:8], "little")
        tbl_u32_c = np.frombuffer(raw_in, dtype="<u4", offset=8).copy()
        cap_u32 = (tbl_mask_c + 1) * 4
        n_mats = max(0, (int(tbl_u32_c.shape[0]) - cap_u32) // 36)

        rl_states = []
        rl_targets = []
        rl_windows = []
        for i, item in enumerate(deck):
            rec = rl_records[i]
            seed = rec.get("verified_seed")
            if seed:
                s_ids = seed_tok_map.get(seed, [])
                if s_ids:
                    cseq = np.zeros((1, win_len), dtype=np.uint32)
                    p_ids = prompts[i][-win_len:]
                    cseq[0, : len(p_ids)] = np.array(p_ids, dtype=np.uint32)
                    cpos = len(p_ids) - 1
                    for tok_t in s_ids:
                        if cpos + 1 >= win_len:
                            cseq[0, :-1] = cseq[0, 1:]
                            cpos = win_len - 2
                        st_c, _ = rs.export_states(cseq, best_model)
                        st_c = st_c.reshape(1, win_len - 1, 12, 2)
                        rl_states.append(st_c[0, min(cpos, win_len - 2)])
                        rl_targets.append(tok_t)
                        cseq[0, cpos + 1] = tok_t
                        cpos += 1
                    rl_windows.append(cseq[0].copy())

        qt_updated = 0
        tag6_steered = 0
        if rl_states and n_mats > 0:
            qt = ResidentQuotientTrain(handles, max_rows=max(64, len(rl_states)),
                                       table_u32_len=max(1 << 23, int(tbl_u32_c.shape[0])),
                                       max_mats=n_mats,
                                       workspace_limit=max(512 << 20, int(tbl_u32_c.shape[0]) * 10 + n_mats * 2048 + (64 << 20)))
            try:
                qt.upload_table(tbl_u32_c)
                # Seed grad_buf from existing weights (old_w * 4) so RL refines without wiping compositional weights
                w_words = tbl_u32_c[cap_u32:cap_u32 + n_mats * 36].reshape(n_mats, 36)[:, 4:36]
                shifts = np.arange(0, 32, 2, dtype=np.uint32)[None, None, :]
                codes = (w_words[:, :, None] >> shifts) & np.uint32(3)
                seed_g = np.where(codes == 1, 4, np.where(codes == 2, -4, 0)).astype(np.int32).reshape(-1)
                qt.upload_grads(seed_g)
                rl_st_arr = np.stack(rl_states, axis=0)
                rl_tgt_arr = np.array(rl_targets, dtype=np.uint32)
                for _ in range(4):
                    qt.train_batch_resident(rl_st_arr, rl_tgt_arr, tbl_mask_c, cap_u32, domain_id=2)
                qt.apply_epoch(n_mats, cap_u32, thresh=4)
                tbl_u32_c, _ = qt.download_table(int(tbl_u32_c.shape[0]))
                qt_updated = len(rl_states)
            finally:
                qt.close()

            # Step B: Solve W_keep-safe Tag-6 Residual (h[8..23]) steering over the RL trajectory
            from x369_steering_guide import apply_residual_steering_and_emit_guide, insert_raw
            if rl_windows:
                rl_win_arr = np.stack(rl_windows, axis=0)
                rl_win_st, _ = rs.export_states(rl_win_arr, best_model)
                rl_win_tgts = rl_win_arr[:, 1:].reshape(-1).astype(np.uint32)
                vocab_path = Path(__file__).resolve().parent.parent / "vocab" / "e8_morpheme_.vocab"
                sg = apply_residual_steering_and_emit_guide(
                    tbl_u32_c, tbl_mask_c,
                    [("lean_rl", 2, rl_win_st, rl_win_arr, rl_win_tgts)],
                    vocab_path, a.output / "rl_steering_guide.json",
                )
                tag6_steered = int(sg["tag6_entries_inserted"])

            # Step C: Insert verified k16 Tag-7 fallbacks directly into compositional table without wiping matrices
            ov_applied = 0
            for (klo, khi), val in overrides.items():
                if insert_raw(tbl_u32_c, tbl_mask_c, int(klo), int(khi), int(val) + 1, 7):
                    ov_applied += 1
            ov_res = {
                "mode": "compositional_quotient_and_tag6_residual",
                "quotient_rl_updates": qt_updated,
                "tag6_residual_steers": tag6_steered,
                "overrides_applied": ov_applied,
                "promoted": ov_applied + tag6_steered,
                "table_slots": tbl_mask_c + 1,
            }
            out_tbl = a.output / "fibre_table.bin"
            with out_tbl.open("wb") as f:
                f.write(tbl_mask_c.to_bytes(4, "little"))
                f.write(tbl_fb_c.to_bytes(4, "little"))
                f.write(tbl_u32_c.tobytes())
            tbl_mask2, tbl_fb2, tbl_u32_2 = tbl_mask_c, tbl_fb_c, tbl_u32_c
        else:
            ov_path = a.output / "tag7_overrides.txt"
            ov_lines = [f"{klo} {khi} {val}\n" for (klo, khi), val in overrides.items()]
            ov_path.write_text("".join(ov_lines))
            ov_res = json.loads(subprocess.check_output(
                [str(a.binary), "fibre-export-overrides", str(a.state_dir), str(ov_path)], text=True
            ))
            tbl_bytes2 = (a.state_dir / "fibre_table.bin").read_bytes()
            tbl_mask2 = int.from_bytes(tbl_bytes2[:4], "little")
            tbl_fb2 = int.from_bytes(tbl_bytes2[4:8], "little")
            tbl_u32_2 = np.frombuffer(tbl_bytes2, dtype="<u4", offset=8)

        fp.upload_table(tbl_u32_2, tbl_mask2, tbl_fb2)
        post_preds, _ = fp.predict_rows(first_states, len(prompts))
        post_toks, _ = gpu_generate_batch(rs, fp, prompts, best_model, a.gen_steps, win_len)
        post_texts = sp_batch_decode(a.tokenizer, post_toks)

        post_first_tok_hits = 0
        post_gpu_solved = 0
        for rec in rl_records:
            idx_r = rec["idx"]
            if not rec["pre_ok"] and rec.get("verified_seed"):
                seed_ids = seed_tok_map.get(rec["verified_seed"], [])
                if seed_ids and (int(post_preds[idx_r]) & 0xFFFF) == seed_ids[0]:
                    post_first_tok_hits += 1
            cand_lines = post_texts[idx_r].splitlines()
            cand_post = cand_lines[0] if cand_lines else ""
            ok_post, _ = check_lean_stdin(a.lean_runner, deck[idx_r]["prefix"] + " " + cand_post + "\n")
            if not ok_post and len(cand_lines) >= 2:
                ok_post, _ = check_lean_stdin(a.lean_runner, deck[idx_r]["prefix"] + " " + "\n".join(cand_lines[:2]) + "\n")
            if ok_post:
                post_gpu_solved += 1
            rec["post_ok"] = ok_post
    finally:
        fp.close()
        rs.close()
        handles.close()

    summary = {
        "schema": "x369.verifier-rl.v1",
        "lemmas_tested": len(deck),
        "pre_gpu_solved": pre_solved,
        "post_gpu_solved": post_gpu_solved,
        "quotient_rl_updates": qt_updated,
        "tag6_residual_steers": tag6_steered,
        "lean_verified_overrides": len(overrides),
        "post_tag7_first_token_hits": post_first_tok_hits,
        "export_result": ov_res,
        "wall_seconds": time.perf_counter() - t0,
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (a.output / "rl_records.json").write_text(json.dumps(rl_records, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
