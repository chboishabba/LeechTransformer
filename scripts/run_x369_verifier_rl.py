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


def keys_u32_k1(h_words_u32: np.ndarray) -> tuple[int, int]:
    """Compute exact k1 (block 0 sites 0..7) FNV-1a/Murmur key matching x369_ternary_fibre_readout.comp."""
    # h_words_u32 shape: (12, 2) -> unpack sites 0..7 from word 0
    w0x = int(h_words_u32[0, 0])
    w0y = int(h_words_u32[0, 1])
    h_lo = 2166136261
    h_hi = 2166136261
    for i in range(8):
        bit = 1 << i
        trit = 0 if (w0x & bit) == 0 else (1 if (w0y & bit) != 0 else -1)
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
            idx = max(0, cur_pos[i] - 1)
            step_st[i] = st[i, idx]
        if t == 0:
            first_states[:] = step_st
        preds, _ = fp.predict_rows(step_st, n)
        for i in range(n):
            tok = int(preds[i])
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
    from gpu_dashi_h4_resident import ResidentFibrePredict, ResidentStructuredStates
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles

    deck = json.loads(a.deck.read_text())[: a.max_lemmas]
    a.output.mkdir(parents=True, exist_ok=True)
    best_model = np.frombuffer(a.model_bin.read_bytes(), dtype="<u4").copy()

    encoded_prefixes = sp_batch_encode(a.tokenizer, [item["prefix"] for item in deck])
    prompts = [ids[-48:] if len(ids) > 48 else ids for ids in encoded_prefixes]
    tactic_seeds = [" decide\n", " rfl\n", " simp\n", " omega\n", " ring\n"]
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
                    klo, khi = keys_u32_k1(first_states[i])
                    overrides[(klo, khi)] = seed_ids[0]
            rl_records.append({
                "idx": i,
                "header": item["header"],
                "pre_ok": False,
                "verified_seed": found_seed,
            })

        # Inject Tag-7 CorrectionSubsystem overrides into fibre_table.bin
        ov_path = a.output / "tag7_overrides.txt"
        ov_lines = [f"{klo} {khi} {val}\n" for (klo, khi), val in overrides.items()]
        ov_path.write_text("".join(ov_lines))
        ov_res = json.loads(subprocess.check_output(
            [str(a.binary), "fibre-export-overrides", str(a.state_dir), str(ov_path)], text=True
        ))

        # Reload table with Tag-7 overrides and verify GPU predictions match verified tactic first token
        tbl_bytes2 = (a.state_dir / "fibre_table.bin").read_bytes()
        tbl_mask2 = int.from_bytes(tbl_bytes2[:4], "little")
        tbl_fb2 = int.from_bytes(tbl_bytes2[4:8], "little")
        tbl_u32_2 = np.frombuffer(tbl_bytes2, dtype="<u4", offset=8)
        fp.upload_table(tbl_u32_2, tbl_mask2, tbl_fb2)
        post_preds, _ = fp.predict_rows(first_states, len(prompts))

        post_first_tok_hits = 0
        for rec in rl_records:
            if not rec["pre_ok"] and rec.get("verified_seed"):
                seed_ids = seed_tok_map.get(rec["verified_seed"], [])
                if seed_ids and int(post_preds[rec["idx"]]) == seed_ids[0]:
                    post_first_tok_hits += 1
    finally:
        fp.close()
        rs.close()
        handles.close()

    summary = {
        "schema": "x369.verifier-rl.v1",
        "lemmas_tested": len(deck),
        "pre_gpu_solved": pre_solved,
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
