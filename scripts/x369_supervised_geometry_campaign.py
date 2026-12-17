"""Integrated supervised campaign for structured_task (384 = 16*3*8):
- GPU-owned coefficient acquisition & selection in VRAM (x369_ternary_structured_acquire)
- Persistent compatible alternative bank + durable atomic checkpoint/restore across disjoint acquisitions
- Lowered PackedTask (X369GEO1) verification via verify_admitted on ResidentX369
- Corrected training accounting (distinct positions, candidate work, selection coverage)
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


def atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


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


def make_structured_bank(rng: np.random.Generator, count: int, lex_w: int, vocab: int, experts: int) -> np.ndarray:
    models = np.zeros((count, TASK_MODEL_STRIDE), dtype=np.uint32)
    for m in range(count):
        models[m, 0] = 384
        models[m, 1] = lex_w
        models[m, 2] = vocab
        models[m, 3] = experts
        models[m, 4] = int(rng.integers(0, 384))
        models[m, 5] = int(rng.integers(0, lex_w))
        for e in range(experts):
            eb = 6 + e * 10
            trits = rng.integers(-1, 2, size=8, dtype=np.int32)
            models[m, eb:eb + 8] = trits.view(np.uint32)
        models[m, 46] = np.int32(rng.integers(-1, 2)).view(np.uint32)
        models[m, 47] = np.int32(rng.choice([-1, 1])).view(np.uint32)
        for d in range(lex_w):
            models[m, 48 + d] = d if m == 0 else int(rng.integers(0, 384))
    return models


def run_acquisition(
    *,
    core: Path,
    binary: Path,
    tokens_path: Path,
    dev_tokens_path: Path | None,
    output_dir: Path,
    state_dir: Path,
    start_win: int,
    end_win: int,
    experts: int,
    bank_models: int,
    batch_windows: int,
    seed: int,
    device_index: int,
    expected_pci_bdf: str,
) -> dict:
    sys.path.insert(0, str(core.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_dashi_h4_resident import ResidentTask
    from gpu_dashi_shader_build import build
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles
    from scripts.x369_geometry_trace import trace_bytes, verify_admitted
    from scripts.x369_resident_task_campaign import coverage

    output_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    vocab, total_win, win_len, mm = read_tokens_memmap(tokens_path)
    if not (0 <= start_win < end_win <= total_win):
        raise ValueError("acquisition window bounds")
    lex_w = 1
    while 3 ** lex_w < vocab:
        lex_w += 1
    corpus_id = hashlib.sha256(tokens_path.read_bytes()[:4096]).hexdigest()

    bank_path = state_dir / "compatible_bank.npy"
    cum_path = state_dir / "cumulative_losses.npy"
    cursor_path = state_dir / "cursor.json"
    if bank_path.exists() and cum_path.exists() and cursor_path.exists():
        meta = json.loads(cursor_path.read_text())
        if int(meta["cursor"]) != start_win:
            raise ValueError(f"noncontiguous supervised cursor: expected {meta['cursor']}, got {start_win}")
        models = np.load(bank_path)
        prior_cum = np.load(cum_path)
    else:
        if start_win != 0:
            raise ValueError("initial acquisition must start at cursor 0")
        rng = np.random.default_rng(seed)
        models = make_structured_bank(rng, bank_models, lex_w, vocab, experts)
        prior_cum = np.zeros((bank_models, 3), dtype=np.uint64)

    t_wall0 = time.perf_counter()
    handles = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=device_index,
            memory_mode="device_local",
            expected_pci_bdf=expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )
    rt = None
    gpu_ms = 0.0
    batch_cum = np.zeros((models.shape[0], 3), dtype=np.uint64)
    gpu_dev_eval = None
    try:
        rt = ResidentTask(
            handles, win_len=win_len, max_batch_windows=batch_windows,
            max_models=models.shape[0], eval_shader="x369_ternary_structured_acquire",
        )
        t_active0 = time.perf_counter()
        for s in range(start_win, end_win, batch_windows):
            e = min(s + batch_windows, end_win)
            chunk = mm["tokens"][s:e].astype(np.uint32)
            res = rt.eval_models(chunk, models, reset_cum=True, select_winner=True)
            gpu_ms += res["submit_to_fence_ms"]
            batch_cum += res["cum"].astype(np.uint64)
        total_cum = prior_cum + batch_cum
        best_idx = min(range(models.shape[0]), key=lambda i: (int(total_cum[i, 0]), int(total_cum[i, 1]), i))
        best_model = models[best_idx]
        active_seconds = time.perf_counter() - t_active0

        if dev_tokens_path is not None:
            _, dev_win, _, dev_mm = read_tokens_memmap(dev_tokens_path)
            dev_u32 = dev_mm["tokens"][:dev_win].astype(np.uint32)
            res_dev = rt.eval_models(dev_u32, best_model[None, :], reset_cum=True, select_winner=True)
            gpu_dev_eval = {
                "tokens": int(dev_win * (win_len - 1)),
                "exact_tokens": int(res_dev["winner"][3]),
                "whole_token_loss": int(res_dev["winner"][1]),
                "trit_loss": int(res_dev["winner"][2]),
                "submit_to_fence_ms": res_dev["submit_to_fence_ms"],
            }
    finally:
        if rt is not None:
            rt.close()

    try:
        # Commit + verify Rust vs GPU parity
        model_bin = output_dir / "structured_model.bin"
        atomic_write_bytes(model_bin, best_model.astype("<u4").tobytes())
        ckpt_path = output_dir / "structured_model.x369"
        acq_transitions = (end_win - start_win) * (win_len - 1)
        cum_transitions = end_win * (win_len - 1)
        commit_out = json.loads(subprocess.check_output(
            [str(binary), "task-commit", corpus_id, str(end_win), str(cum_transitions),
             str(int(total_cum[best_idx, 0])), str(int(total_cum[best_idx, 1])),
             str(model_bin), str(ckpt_path)], text=True))

        rust_dev_eval = None
        if dev_tokens_path is not None:
            rust_dev_eval = json.loads(subprocess.check_output(
                [str(binary), "structured-eval", str(dev_tokens_path), corpus_id, str(ckpt_path)], text=True))
            assert gpu_dev_eval is not None
            rust_dev_eval["structured_parity"] = (
                rust_dev_eval["tokens"] == gpu_dev_eval["tokens"] and
                rust_dev_eval["exact_tokens"] == gpu_dev_eval["exact_tokens"] and
                rust_dev_eval["whole_token_loss"] == gpu_dev_eval["whole_token_loss"] and
                rust_dev_eval["trit_loss"] == gpu_dev_eval["trit_loss"]
            )
            if not rust_dev_eval["structured_parity"]:
                raise RuntimeError("structured_eval GPU-vs-Rust mismatch")

        # Lower winning structured_task member to PackedTask (X369GEO1) and verify on ResidentX369
        sample_steps = ",".join(str(int(x)) for x in mm["tokens"][start_win, :16])
        fixture_dir = output_dir / "geo_trace"
        subprocess.check_output(
            [str(binary), "structured-packed-fixture", corpus_id, str(ckpt_path),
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

    # Durable atomic publication only after both GPU eval parity and PackedTask trace verification pass
    atomic_write_bytes(bank_path, np.save.__wrapped__ if False else _npy_bytes(models))
    atomic_write_bytes(cum_path, _npy_bytes(total_cum))
    atomic_write_text(cursor_path, json.dumps({
        "cursor": end_win,
        "corpus_id": corpus_id,
        "best_idx": best_idx,
        "verified_trace_sha256": geo_res["verified_trace_sha256"],
        "checkpoint": str(ckpt_path),
    }, indent=2) + "\n")

    wall_seconds = time.perf_counter() - t_wall0
    n_win = end_win - start_win
    n_batches = max(1, (n_win + batch_windows - 1) // batch_windows)
    acct = coverage(n_win, win_len, batch_windows, n_batches, int(models.shape[0]), active_seconds)
    summary = {
        "schema": "x369.supervised-geometry-campaign.v1",
        "start_win": start_win,
        "end_win": end_win,
        "acquisition_transitions": acq_transitions,
        "cumulative_transitions": cum_transitions,
        "bank_models": int(models.shape[0]),
        "best_idx": best_idx,
        "active_seconds": active_seconds,
        "wall_seconds": wall_seconds,
        "gpu_submit_to_fence_ms": gpu_ms,
        "accounting": acct,
        "commit": commit_out,
        "gpu_dev_eval": gpu_dev_eval,
        "rust_dev_eval": rust_dev_eval,
        "packed_task_verify": {
            "diagnostic": geo_res["diagnostic"],
            "steps": len(geo_res["outputs"]),
            "verified_trace_sha256": geo_res["verified_trace_sha256"],
            "trace_bytes_ok": len(out_bytes) == len(expected) and len(hist_bytes) == len(expected),
        },
        "durable_state_dir": str(state_dir),
    }
    atomic_write_text(output_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def _npy_bytes(arr: np.ndarray) -> bytes:
    import io
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--dev-tokens", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--state-dir", type=Path, required=True)
    p.add_argument("--start-win", type=int, default=0)
    p.add_argument("--end-win", type=int, required=True)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--bank-models", type=int, default=128)
    p.add_argument("--batch-windows", type=int, default=2048)
    p.add_argument("--seed", type=int, default=369)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    a = p.parse_args()
    summary = run_acquisition(
        core=a.core, binary=a.binary, tokens_path=a.tokens, dev_tokens_path=a.dev_tokens,
        output_dir=a.output, state_dir=a.state_dir, start_win=a.start_win, end_win=a.end_win,
        experts=a.experts, bank_models=a.bank_models, batch_windows=a.batch_windows,
        seed=a.seed, device_index=a.device_index, expected_pci_bdf=a.expected_pci_bdf,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
