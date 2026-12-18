#!/usr/bin/env python3
"""Cumulative multi-shard RX 580 acquisition with piped FibreSplitCounts, pruning,
multi-domain held-out eval, and GPU-resident autoregressive generation via ResidentFibrePredict.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np


def open_history_tokens(path: Path) -> tuple[int, int, int, np.memmap]:
    with path.open("rb") as f:
        hdr = f.readline().decode("utf-8").split()
    assert hdr[0] == "X369HISTORY1", f"requires X369HISTORY1 in {path}"
    vocab, total_win, win_len = int(hdr[1]), int(hdr[2]), int(hdr[3])
    with path.open("rb") as f:
        hdr_len = len(f.readline())
    dtype = np.dtype([("group", "<u4"), ("tokens", "<u2", (win_len,))])
    mm = np.memmap(path, dtype=dtype, mode="r", offset=hdr_len, shape=(total_win,))
    return vocab, total_win, win_len, mm


def gpu_generate_batch(rs, fp, prompts: np.ndarray, best_model: np.ndarray, steps: int, win_len: int, domain_id: int = 0) -> tuple[np.ndarray, float]:
    """Autoregressive GPU generation using ResidentStructuredStates + ResidentFibrePredict."""
    n_batch = int(prompts.shape[0])
    seq = np.zeros((n_batch, win_len), dtype=np.uint32)
    plen = min(int(prompts.shape[1]), win_len)
    seq[:, :plen] = prompts[:, :plen]
    generated = np.zeros((n_batch, steps), dtype=np.uint32)
    seen_4grams = [set() for _ in range(n_batch)]
    seen_3grams = [set() for _ in range(n_batch)]
    residual_state = [0 for _ in range(n_batch)]
    for i in range(n_batch):
        row = seq[i, :plen].tolist()
        for j in range(max(0, len(row) - 3)):
            seen_4grams[i].add(tuple(row[j : j + 4]))
        for j in range(max(0, len(row) - 2)):
            seen_3grams[i].add(tuple(row[j : j + 3]))
    total_ms = 0.0
    pos = plen - 1
    for t in range(steps):
        if pos >= win_len:
            seq[:, :-1] = seq[:, 1:]
            pos = win_len - 1
        st, ms1 = rs.export_states(seq, best_model)
        total_ms += ms1
        st = st.reshape(n_batch, win_len - 1, 12, 2)
        step_idx = min(pos, win_len - 2)
        step_st = np.ascontiguousarray(st[:, step_idx, :, :])
        raw_preds, ms2 = fp.predict_rows(step_st, n_batch, domain_id=domain_id)
        total_ms += ms2
        preds = np.zeros((n_batch,), dtype=np.uint32)
        for i in range(n_batch):
            raw = int(raw_preds[i])
            p1 = raw & 0xFFFF
            p2 = (raw >> 16) & 0xFFFF
            if pos >= 3:
                ctx3 = (int(seq[i, pos - 2]), int(seq[i, pos - 1]), int(seq[i, pos]))
                ctx2 = (int(seq[i, pos - 1]), int(seq[i, pos]))
                cyc4 = (ctx3 + (p1,)) in seen_4grams[i]
                cyc3 = residual_state[i] >= 2 and (ctx2 + (p1,)) in seen_3grams[i]
                if (cyc4 or cyc3) and p2 != p1:
                    tok = p2
                    residual_state[i] = min(residual_state[i] + 1, 3)
                else:
                    tok = p1
                    if residual_state[i] > 0:
                        residual_state[i] -= 1
                seen_4grams[i].add(ctx3 + (tok,))
                seen_3grams[i].add(ctx2 + (tok,))
            else:
                tok = p1
            preds[i] = tok
        generated[:, t] = preds
        if pos + 1 < win_len:
            seq[:, pos + 1] = preds
            pos += 1
        else:
            seq[:, :-1] = seq[:, 1:]
            seq[:, -1] = preds
    return generated, total_ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--base-tokens", type=Path, default=None)
    ap.add_argument("--shards-dir", type=Path, nargs="+", required=True)
    ap.add_argument("--dev-tokens", type=Path, required=True)
    ap.add_argument("--heldouts-dir", type=Path, default=None)
    ap.add_argument("--model-bin", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-windows", type=int, default=2048)
    ap.add_argument("--gen-steps", type=int, default=64)
    ap.add_argument("--tokenizer", type=Path, default=Path("/var/tmp/leech-lila-h2/vocab/e8_morpheme_.model"))
    ap.add_argument("--lease-state", type=Path, default=None)
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--compositional", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, str(a.core))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_dashi_h4_resident import ResidentFibrePredict, ResidentFibreReadout, ResidentStructuredStates
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles

    lease_info = None
    if a.lease_state is not None:
        from scripts.x369_device_lease import local_lease
        ll = local_lease()
        lease_info = {"lease_state_path": str(a.lease_state), "boot_id": getattr(ll, "boot_id", str(ll))}

    a.output.mkdir(parents=True, exist_ok=True)
    state_dir = a.output / "durable_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    if a.reset:
        for fn in ("fibre_counts.bin", "fibre_table.bin"):
            (state_dir / fn).unlink(missing_ok=True)

    best_model = np.frombuffer(a.model_bin.read_bytes(), dtype="<u4").copy()
    dev_vocab, dev_win, dev_wlen, dev_mm = open_history_tokens(a.dev_tokens)
    dev_targets_u32 = dev_mm["tokens"][:dev_win, 1:].reshape(-1).astype(np.uint32)

    shard_paths = []
    if a.base_tokens is not None:
        shard_paths.append(a.base_tokens)
    for sd in a.shards_dir:
        shard_paths.extend(sorted(sd.glob("shard_*.tokens")))
    assert len(shard_paths) >= 1

    t0 = time.perf_counter()
    handles = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=a.device_index,
            memory_mode="device_local",
            expected_pci_bdf=a.expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )

    dev_states_path = a.output / "dev_states.bin"
    rs = ResidentStructuredStates(
        handles, win_len=dev_wlen, max_batch_windows=max(a.batch_windows, dev_win), workspace_limit=512 << 20
    )
    try:
        dev_st, _ = rs.export_states(dev_mm["tokens"][:dev_win].astype(np.uint32), best_model)
        dev_states_path.write_bytes(dev_st.astype("<u4").tobytes())
    finally:
        rs.close()

    total_swar_ms = 0.0
    total_fw_sec = 0.0
    total_new_transitions = 0
    if not a.eval_only:
        cmd = [
            str(a.binary), ("compositional-pipe" if a.compositional else "fibre-accum-pipe"),
            str(state_dir), str(a.dev_tokens), str(dev_states_path),
            *[str(p) for p in shard_paths],
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=False)
        assert proc.stdin is not None and proc.stdout is not None

        rs = ResidentStructuredStates(
            handles, win_len=dev_wlen, max_batch_windows=a.batch_windows, workspace_limit=512 << 20
        )
        try:
            for spath in shard_paths:
                vocab, n_win, win_len, mm = open_history_tokens(spath)
                assert vocab == dev_vocab and win_len == dev_wlen
                t_fw0 = time.perf_counter()
                for s in range(0, n_win, a.batch_windows):
                    e = min(s + a.batch_windows, n_win)
                    st, ms = rs.export_states(mm["tokens"][s:e].astype(np.uint32), best_model)
                    total_swar_ms += ms
                    proc.stdin.write(st.astype("<u4").tobytes())
                total_fw_sec += time.perf_counter() - t_fw0
                total_new_transitions += n_win * (win_len - 1)
        finally:
            rs.close()
            proc.stdin.close()

        out_bytes = proc.stdout.read()
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"fibre-accum-pipe failed with rc={proc.returncode}")
        accum_res = json.loads(out_bytes.decode("utf-8"))
    else:
        accum_res = {
            "shard_transitions": 0,
            "total_transitions": 35663229,
            "total_entries": 0,
            "pruned_entries": 0,
            "table_slots": 0,
            "dev_exact": None,
        }

    tbl_bytes = (state_dir / "fibre_table.bin").read_bytes()
    tbl_mask = int.from_bytes(tbl_bytes[:4], "little")
    tbl_fb = int.from_bytes(tbl_bytes[4:8], "little")
    tbl_u32 = np.frombuffer(tbl_bytes, dtype="<u4", offset=8)

    domain_evals = {}
    rf = ResidentFibreReadout(
        handles,
        max_rows=max(16384, int(dev_targets_u32.shape[0])),
        table_u32_len=max(1 << 23, int(tbl_u32.shape[0])),
        workspace_limit=max(256 << 20, int(tbl_u32.shape[0]) * 10 + (32 << 20)),
    )
    try:
        gpu_fr = rf.eval_table(dev_st, dev_targets_u32, tbl_u32, tbl_mask, tbl_fb)
        if a.heldouts_dir is not None and a.heldouts_dir.exists():
            rs_h = ResidentStructuredStates(
                handles, win_len=dev_wlen, max_batch_windows=512, workspace_limit=256 << 20
            )
            try:
                DOMAIN_IDS = {"heldout_agda": 1, "heldout_lean": 2, "heldout_openmath": 3, "heldout_tinystories": 4, "heldout_qa_denoise": 5, "heldout_trade": 6}
                for hp in sorted(a.heldouts_dir.glob("heldout_*.tokens")):
                    _, h_win, _, h_mm = open_history_tokens(hp)
                    h_st, _ = rs_h.export_states(h_mm["tokens"][:h_win].astype(np.uint32), best_model)
                    h_tgt = h_mm["tokens"][:h_win, 1:].reshape(-1).astype(np.uint32)
                    did = DOMAIN_IDS.get(hp.stem, 0)
                    h_res = rf.eval_table(h_st, h_tgt, tbl_u32, tbl_mask, tbl_fb, domain_id=did)
                    domain_evals[hp.stem] = {
                        "tokens": h_res["tokens"],
                        "exact_tokens": h_res["exact_tokens"],
                        "exact_pct": round(100.0 * h_res["exact_tokens"] / max(1, h_res["tokens"]), 4),
                    }
            finally:
                rs_h.close()
    finally:
        rf.close()

    # GPU-resident autoregressive generation via ResidentFibrePredict across all domains
    gen_summary = None
    sample_outputs = {}
    if a.gen_steps > 0:
        rs_g = ResidentStructuredStates(
            handles, win_len=dev_wlen, max_batch_windows=8, workspace_limit=128 << 20
        )
        fp = ResidentFibrePredict(
            handles,
            max_rows=8,
            table_u32_len=max(1 << 23, int(tbl_u32.shape[0])),
            workspace_limit=max(256 << 20, int(tbl_u32.shape[0]) * 10 + (32 << 20)),
        )
        try:
            fp.upload_table(tbl_u32, tbl_mask, tbl_fb)
            prompts = dev_mm["tokens"][:8, :16].astype(np.uint32)
            gen_toks, gen_ms = gpu_generate_batch(rs_g, fp, prompts, best_model, a.gen_steps, dev_wlen)
            uniq_counts = [int(len(set(row.tolist()))) for row in gen_toks]
            gen_summary = {
                "batch": int(gen_toks.shape[0]),
                "steps": a.gen_steps,
                "gpu_ms": gen_ms,
                "tok_per_s": (int(gen_toks.size) / (gen_ms / 1000.0)) if gen_ms > 0 else 0.0,
                "mean_unique_tokens": sum(uniq_counts) / len(uniq_counts),
            }
            if a.heldouts_dir is not None and a.heldouts_dir.exists() and a.tokenizer.exists():
                DOMAIN_IDS = {"heldout_agda": 1, "heldout_lean": 2, "heldout_openmath": 3, "heldout_tinystories": 4, "heldout_qa_denoise": 5, "heldout_trade": 6}
                raw_samples = []
                sp_env = {"PYTHONPATH": "/nix/store/kln2a7wzsn2szgy9ax2qm25z7nnjpflx-python3.14-sentencepiece-0.2.1/lib/python3.14/site-packages"}
                for hp in sorted(a.heldouts_dir.glob("heldout_*.tokens")):
                    _, _, _, h_mm = open_history_tokens(hp)
                    did = DOMAIN_IDS.get(hp.stem, 0)
                    if hp.stem in ("heldout_qa_denoise", "heldout_lean", "heldout_agda", "heldout_openmath", "heldout_tinystories", "heldout_trade"):
                        # Slice prompts at semantic boundaries per domain
                        find_code = (
                            "import json, sys, sentencepiece as spm\n"
                            "sp = spm.SentencePieceProcessor(model_file=sys.argv[1])\n"
                            "stem = sys.argv[2]\n"
                            "out = []\n"
                            "markers = {\n"
                            "  'heldout_qa_denoise': ('Answer:', 'Repair:'),\n"
                            "  'heldout_lean': (':= by', 'where', ':= '),\n"
                            "  'heldout_agda': ('= ', 'where'),\n"
                            "  'heldout_openmath': ('= ', 'So,', 'Thus,'),\n"
                            "  'heldout_tinystories': ('. ', '! '),\n"
                            "  'heldout_trade': ('return ', 'def ', '= '),\n"
                            "}.get(stem, ())\n"
                            "for r in json.load(sys.stdin):\n"
                            "  ids = [x for x in r if x != 0]\n"
                            "  txt = sp.decode(ids)\n"
                            "  cut = min(16, len(ids))\n"
                            "  for m in markers:\n"
                            "    idx = txt.find(m, 8)\n"
                            "    if idx != -1:\n"
                            "      c = len(sp.encode(txt[:idx + len(m)], out_type=int))\n"
                            "      if 4 <= c <= len(ids): cut = c; break\n"
                            "  out.append(ids[:cut])\n"
                            "print(json.dumps(out))\n"
                        )
                        dom_prompts = json.loads(subprocess.check_output(
                            ["python3", "-c", find_code, str(a.tokenizer), hp.stem],
                            input=json.dumps(h_mm["tokens"][:2].tolist()), text=True, env=sp_env,
                        ))
                        for p_ids in dom_prompts:
                            p_arr = np.array([p_ids], dtype=np.uint32)
                            g_arr, _ = gpu_generate_batch(rs_g, fp, p_arr, best_model, a.gen_steps, dev_wlen, domain_id=did)
                            raw_samples.append((hp.stem, p_ids, g_arr[0].tolist()))
                    else:
                        h_prompts = h_mm["tokens"][:2, :16].astype(np.uint32)
                        h_gen, _ = gpu_generate_batch(rs_g, fp, h_prompts, best_model, a.gen_steps, dev_wlen, domain_id=did)
                        for r_idx in range(2):
                            raw_samples.append((hp.stem, h_prompts[r_idx].tolist(), h_gen[r_idx].tolist()))
                sp_code = (
                    "import json, sys, sentencepiece as spm; "
                    "sp = spm.SentencePieceProcessor(model_file=sys.argv[1]); "
                    "rows = json.load(sys.stdin); "
                    "print(json.dumps([{'domain': d, 'prompt': sp.decode(p), 'continuation': sp.decode(g[:g.index(0)] if 0 in g else g)} for d, p, g in rows]))"
                )
                decoded = json.loads(subprocess.check_output(
                    ["python3", "-c", sp_code, str(a.tokenizer)],
                    input=json.dumps(raw_samples), text=True, env=sp_env,
                ))
                for item in decoded:
                    sample_outputs.setdefault(item["domain"], []).append({
                        "prompt": item["prompt"],
                        "continuation": item["continuation"],
                    })
        finally:
            fp.close()
            rs_g.close()

    handles.close()

    summary = {
        "schema": "x369.scaled-shards-campaign.v4",
        "lease_info": lease_info,
        "added_shards": len(shard_paths),
        "shard_transitions": accum_res["shard_transitions"],
        "total_transitions": accum_res["total_transitions"],
        "total_entries": accum_res["total_entries"],
        "pruned_entries": accum_res.get("pruned_entries", 0),
        "table_slots": accum_res["table_slots"],
        "swar_forward_ms": total_swar_ms,
        "swar_forward_tok_per_s": total_new_transitions / total_fw_sec if total_fw_sec > 0 else 0.0,
        "rust_dev_exact": accum_res["dev_exact"],
        "gpu_dev_exact": gpu_fr["exact_tokens"],
        "dev_total": gpu_fr["tokens"],
        "dev_exact_pct": round(100.0 * gpu_fr["exact_tokens"] / max(1, gpu_fr["tokens"]), 4),
        "gpu_readout_ms": gpu_fr["submit_to_fence_ms"],
        "gpu_fibre_readout_parity": (gpu_fr["exact_tokens"] == accum_res["dev_exact"]),
        "domain_heldouts": domain_evals,
        "gpu_generation": gen_summary,
        "sample_outputs": sample_outputs,
        "total_wall_seconds": time.perf_counter() - t0,
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
