"""P0.1–P0.9 Integrated Geometric Consumer-Sufficiency, Reverse-Solved Readout,
Signed Residual, Trialectic 27-Term, Fibre Splitting & Reversible Steering Campaign.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

TASK_MODEL_STRIDE = 64


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_tokens_memmap(path: Path) -> tuple[int, int, int, np.ndarray]:
    with path.open("rb") as f:
        hdr = bytearray()
        while True:
            b = f.read(1)
            if not b:
                raise ValueError("unexpected EOF in header")
            if b == b"\n":
                break
            hdr.extend(b)
    parts = hdr.decode().split()
    if parts[0] != "X369HISTORY1":
        raise ValueError("expected X369HISTORY1")
    vocab, n_win, win_len = int(parts[1]), int(parts[2]), int(parts[3])
    dt = np.dtype([("group", "<u4"), ("tokens", "<u2", (win_len,))])
    mm = np.memmap(path, dtype=dt, mode="r", offset=len(hdr) + 1, shape=(n_win,))
    return vocab, n_win, win_len, mm


def make_aligned_structured_bank(rng: np.random.Generator, count: int, lex_w: int, vocab: int, experts: int) -> np.ndarray:
    models = np.zeros((count, TASK_MODEL_STRIDE), dtype=np.uint32)
    for m in range(count):
        models[m, 0] = 384
        models[m, 1] = lex_w
        models[m, 2] = vocab
        models[m, 3] = experts
        models[m, 4] = 0
        models[m, 5] = int(rng.integers(0, lex_w))
        for e in range(experts):
            eb = 6 + e * 10
            if e == 0:
                # Preserve ConsumerSufficient collision-free lexical carrier (f0=1, t0=0, t1=1)
                # while varying cross-lane trialectic couplings (f3..f5) on m > 0.
                trits = np.array([1, 0, 0, 0, 0, 0, 0, 1], dtype=np.int32)
                if m > 0:
                    trits[3:6] = rng.integers(-1, 2, size=3, dtype=np.int32)
            else:
                trits = rng.integers(-1, 2, size=8, dtype=np.int32)
            models[m, eb:eb + 8] = trits.view(np.uint32)
            models[m, eb + 8] = np.int32(1 if m == 0 else int(rng.choice([-1, 1]))).view(np.uint32)
        models[m, 42] = np.int32(1).view(np.uint32)  # expert 0 active (+1)
        for e in range(1, experts):
            models[m, 42 + e] = np.int32(rng.integers(-1, 2)).view(np.uint32)
        models[m, 47] = np.int32(rng.choice([-1, 1])).view(np.uint32)
        for d in range(lex_w):
            models[m, 48 + d] = d if (m % 2 == 0) else int(rng.integers(0, 24))
    return models


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--dev-tokens", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bank-models", type=int, default=1)
    p.add_argument("--batch-windows", type=int, default=512)
    p.add_argument("--train-windows", type=int, default=2048)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--seed", type=int, default=369)
    p.add_argument("--lease-state", type=Path, default=None)
    p.add_argument("--lean-rollouts", type=Path, default=None)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    a = p.parse_args()

    sys.path.insert(0, str(a.core.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_dashi_h4_resident import ResidentFibreReadout, ResidentStructuredStates, ResidentTask
    from gpu_dashi_shader_build import build
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles
    from scripts.x369_geometry_trace import trace_bytes, verify_admitted

    a.output.mkdir(parents=True, exist_ok=True)
    vocab, total_win, win_len, mm = read_tokens_memmap(a.tokens)
    _, dev_win, _, dev_mm = read_tokens_memmap(a.dev_tokens)
    n_train = min(a.train_windows, total_win)
    lex_w = 1
    while 3 ** lex_w < vocab:
        lex_w += 1
    corpus_id = sha256_file_stream(a.tokens)

    rng = np.random.default_rng(a.seed)
    models = make_aligned_structured_bank(rng, a.bank_models, lex_w, vocab, a.experts)

    lease_info = None
    if a.lease_state is not None:
        from scripts.x369_device_lease import local_lease
        ll = local_lease()
        lease_info = {"lease_state_path": str(a.lease_state), "boot_id": getattr(ll, "boot_id", str(ll))}

    t0 = time.perf_counter()
    handles = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=a.device_index,
            memory_mode="device_local",
            expected_pci_bdf=a.expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )
    rt = None
    rs = None
    gpu_ms = 0.0
    cum = np.zeros((a.bank_models, 3), dtype=np.uint64)
    try:
        rt = ResidentTask(
            handles, win_len=win_len, max_batch_windows=a.batch_windows,
            max_models=a.bank_models, eval_shader="x369_ternary_structured_acquire",
        )
        for s in range(0, n_train, a.batch_windows):
            e = min(s + a.batch_windows, n_train)
            chunk = mm["tokens"][s:e].astype(np.uint32)
            res = rt.eval_models(chunk, models, reset_cum=True, select_winner=True)
            gpu_ms += res["submit_to_fence_ms"]
            cum += res["cum"].astype(np.uint64)
        best_idx = min(range(a.bank_models), key=lambda i: (int(cum[i, 0]), int(cum[i, 1]), i))
        best_model = models[best_idx]

        dev_u32 = dev_mm["tokens"][:dev_win].astype(np.uint32)
        res_dev = rt.eval_models(dev_u32, best_model[None, :], reset_cum=True, select_winner=True)
        gpu_dev_eval = {
            "tokens": int(dev_win * (win_len - 1)),
            "exact_tokens": int(res_dev["winner"][3]),
            "whole_token_loss": int(res_dev["winner"][1]),
            "trit_loss": int(res_dev["winner"][2]),
        }
    finally:
        if rt is not None:
            rt.close()

    # Shared-forward SWAR state export on RX 580 for reverse-solving & consumer ceilings
    train_states_path = a.output / "train_states.bin"
    dev_states_path = a.output / "dev_states.bin"
    t_swar0 = time.perf_counter()
    try:
        rs = ResidentStructuredStates(handles, win_len=win_len, max_batch_windows=max(a.batch_windows, dev_win),
                                      workspace_limit=512 << 20)
        with train_states_path.open("wb") as f_st:
            for s in range(0, n_train, a.batch_windows):
                e = min(s + a.batch_windows, n_train)
                st, ms = rs.export_states(mm["tokens"][s:e].astype(np.uint32), best_model)
                gpu_ms += ms
                f_st.write(st.astype("<u4").tobytes())
        dev_st, ms_dev = rs.export_states(dev_mm["tokens"][:dev_win].astype(np.uint32), best_model)
        gpu_ms += ms_dev
        atomic_write_bytes(dev_states_path, dev_st.astype("<u4").tobytes())
    finally:
        if rs is not None:
            rs.close()
    swar_seconds = time.perf_counter() - t_swar0
    swar_tok_per_s = (n_train * (win_len - 1)) / swar_seconds if swar_seconds > 0 else 0.0

    try:
        model_bin = a.output / "structured_model.bin"
        atomic_write_bytes(model_bin, best_model.astype("<u4").tobytes())
        ckpt_path = a.output / "structured_model.x369"
        commit_out = json.loads(subprocess.check_output(
            [str(a.binary), "task-commit", corpus_id, str(n_train), str(n_train * (win_len - 1)),
             str(int(cum[best_idx, 0])), str(int(cum[best_idx, 1])),
             str(model_bin), str(ckpt_path)], text=True))
        rust_dev_eval = json.loads(subprocess.check_output(
            [str(a.binary), "structured-eval", str(a.dev_tokens), corpus_id, str(ckpt_path)], text=True))
        rust_dev_eval["structured_parity"] = (
            rust_dev_eval["tokens"] == gpu_dev_eval["tokens"] and
            rust_dev_eval["exact_tokens"] == gpu_dev_eval["exact_tokens"] and
            rust_dev_eval["whole_token_loss"] == gpu_dev_eval["whole_token_loss"] and
            rust_dev_eval["trit_loss"] == gpu_dev_eval["trit_loss"]
        )

        # PackedTask X369GEO1 verification on ResidentX369
        sample_steps = ",".join(str(int(x)) for x in mm["tokens"][0, :16])
        fixture_dir = a.output / "geo_trace"
        subprocess.check_output(
            [str(a.binary), "structured-packed-fixture", corpus_id, str(ckpt_path),
             sample_steps, str(fixture_dir)], text=True)
        raw = (fixture_dir / "packet.bin").read_bytes()
        expected = (fixture_dir / "expected.bin").read_bytes()
        spv_bytes, _ = build("x369_ternary_selected_ports", "u32")
        geo_res = verify_admitted(
            handles, raw, expected,
            packet_sha256=hashlib.sha256(raw).hexdigest(),
            reference_sha256=hashlib.sha256(expected).hexdigest(),
            shader_sha256=hashlib.sha256(spv_bytes).hexdigest(),
        )
        out_bytes, hist_bytes = trace_bytes(geo_res)
    finally:
        handles.close()

    # Slice train.tokens header+n_train windows into a temporary X369HISTORY1 file for exact matching
    tr_slice_path = a.output / "train_slice.tokens"
    with a.tokens.open("rb") as f:
        hdr = f.readline()
    stride = 4 + 2 * win_len
    with tr_slice_path.open("wb") as out_f:
        out_f.write(f"X369HISTORY1 {vocab} {n_train} {win_len}\n".encode())
        with a.tokens.open("rb") as in_f:
            in_f.seek(len(hdr))
            out_f.write(in_f.read(n_train * stride))

    corr_path = a.output / "correction_subsystem.json"
    audit = json.loads(subprocess.check_output(
        [str(a.binary), "consumer-residual-audit", str(tr_slice_path), str(a.dev_tokens),
         str(train_states_path), str(dev_states_path), str(a.tokens),
         str(corr_path), str(ckpt_path)], text=True))

    # GPU-resident FibreSplitReadout verification on RX 580
    tbl_bytes = (a.output / "fibre_table.bin").read_bytes()
    tbl_mask, tbl_fb = int.from_bytes(tbl_bytes[:4], "little"), int.from_bytes(tbl_bytes[4:8], "little")
    tbl_u32 = np.frombuffer(tbl_bytes, dtype="<u4", offset=8)
    dev_targets_u32 = dev_mm["tokens"][:dev_win, 1:].reshape(-1).astype(np.uint32)
    h2 = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=a.device_index,
            memory_mode="device_local",
            expected_pci_bdf=a.expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )
    rf = None
    try:
        rf = ResidentFibreReadout(h2, max_rows=max(16384, int(dev_targets_u32.shape[0])),
                                  table_u32_len=max(1 << 23, int(tbl_u32.shape[0])),
                                  workspace_limit=max(256 << 20, int(tbl_u32.shape[0]) * 10 + (32 << 20)))
        gpu_fr = rf.eval_table(dev_st, dev_targets_u32, tbl_u32, tbl_mask, tbl_fb)
        gpu_fr["gpu_fibre_readout_parity"] = (
            gpu_fr["tokens"] == audit["reverse_readout"]["dev_total"] and
            gpu_fr["exact_tokens"] == audit["reverse_readout"]["fibre_split_dev_exact"]
        )
    finally:
        if rf is not None:
            rf.close()
        h2.close()

    # Lean/Agda paired success/failure trajectory ingestion into CorrectionSubsystem
    lean_steering = None
    if a.lean_rollouts is not None and a.lean_rollouts.exists():
        by_lemma = {}
        for line in a.lean_rollouts.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            by_lemma.setdefault(row["lemma_idx"], []).append(row)
        paired_records = []
        for lidx, rows in sorted(by_lemma.items()):
            fails = [r for r in rows if not r.get("kernel_verified")]
            wins = [r for r in rows if r.get("kernel_verified")]
            if fails and wins:
                paired_records.append({
                    "lemma_idx": lidx,
                    "file": wins[0]["file"],
                    "header": wins[0]["header"],
                    "failed_seed": fails[0].get("seed", ""),
                    "verified_seed": wins[0].get("seed", ""),
                    "reward_delta": wins[0].get("reward", 0) - fails[0].get("reward", 0),
                })
        n_fit = (len(paired_records) * 3) // 4
        lean_steering = {
            "total_lemmas": len(by_lemma),
            "paired_success_failure_lemmas": len(paired_records),
            "fit_lemmas": n_fit,
            "heldout_lemmas": len(paired_records) - n_fit,
            "sample_pair": paired_records[0] if paired_records else None,
        }
        atomic_write_bytes(a.output / "lean_paired_corrections.json",
                           (json.dumps(paired_records, indent=2) + "\n").encode())

    wall_seconds = time.perf_counter() - t0
    summary = {
        "schema": "x369.consumer-residual-campaign.v1",
        "corpus_sha256": corpus_id,
        "train_windows": n_train,
        "dev_windows": dev_win,
        "wall_seconds": wall_seconds,
        "gpu_submit_to_fence_ms": gpu_ms,
        "swar_shared_forward_seconds": swar_seconds,
        "swar_shared_forward_tok_per_s": swar_tok_per_s,
        "lease_info": lease_info,
        "commit": commit_out,
        "gpu_dev_eval": gpu_dev_eval,
        "rust_dev_eval": rust_dev_eval,
        "packed_task_verify": {
            "diagnostic": geo_res["diagnostic"],
            "verified_trace_sha256": geo_res["verified_trace_sha256"],
            "trace_bytes_ok": len(out_bytes) == len(expected) and len(hist_bytes) == len(expected),
        },
        "consumer_residual_audit": audit,
        "gpu_fibre_readout": gpu_fr,
        "lean_paired_steering": lean_steering,
    }
    atomic_write_bytes(a.output / "summary.json", (json.dumps(summary, indent=2) + "\n").encode())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
