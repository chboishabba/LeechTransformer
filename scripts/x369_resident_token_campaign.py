"""GPU-resident 423-class future-credit streaming campaign over X369PBIN1.

Zero per-batch subprocesses, zero per-batch JSON, zero per-batch disk writes,
and GPU-side token-to-histogram reduction via x369_ternary_token_hist.comp.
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

ROOT = Path(__file__).resolve().parents[1]


def build_seed_packet(vocab: int, width: int, digits: int, windows: int) -> dict:
    # Minimal valid x369.credit-future.v1 seed packet for ResidentX369 initialization
    counts = [0] * (digits * 36)
    for i in range(digits):
        counts[i * 36 + 0] = windows
        counts[i * 36 + 9] = windows
    return {
        "schema": "x369.credit-future.v1",
        "vocab": vocab,
        "width": width,
        "digits": digits,
        "windows": windows,
        "transitions": 2 * windows,
        "counts": counts,
    }


def read_pbin_header(path: Path) -> tuple[int, int, int]:
    with path.open("rb") as f:
        hdr = f.read(24)
    if len(hdr) != 24 or hdr[:8] != b"X369PBIN":
        raise ValueError("invalid X369PBIN header")
    vocab = int.from_bytes(hdr[8:12], "little")
    width = int.from_bytes(hdr[12:16], "little")
    windows = int.from_bytes(hdr[16:24], "little")
    return vocab, width, windows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--pbin", type=Path, required=True)
    p.add_argument("--dev-pbin", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus-id", default="lila_resident_h2_v1")
    p.add_argument("--batch-windows", type=int, default=65536)
    p.add_argument("--start-window", type=int, default=0)
    p.add_argument("--max-windows", type=int, default=0)
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--prior-table", type=Path, default=None)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    p.add_argument("--verify-parity", action="store_true")
    p.add_argument("--commit-checkpoint", action="store_true")
    a = p.parse_args()

    sys.path.insert(0, str(a.core.resolve()))
    from gpu_dashi_x369_resident import ResidentX369
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles
    from gpu_dashi_shader_build import build

    a.output.mkdir(parents=True, exist_ok=True)
    vocab, width, total_win = read_pbin_header(a.pbin)
    digits = 1
    while 3 ** digits < vocab:
        digits += 1

    end_limit = total_win if a.max_windows <= 0 else min(total_win, a.start_window + a.max_windows)
    if a.start_window >= end_limit:
        raise ValueError("empty window range")

    mm = np.memmap(a.pbin, dtype="<u4", mode="r", offset=24, shape=(total_win, 3))
    if a.prior_table is not None:
        prior_credit = np.frombuffer(a.prior_table.read_bytes(), dtype="<u4").astype(np.uint32).reshape(digits, 423)
    else:
        prior_credit = np.zeros((digits, 423), dtype=np.uint32)

    _, shader_rec = build("x369_ternary_credit_batch", "u32")
    seed_packet = build_seed_packet(vocab, width, digits, min(a.batch_windows, end_limit - a.start_window))

    t_wall0 = time.perf_counter()
    handles = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=a.device_index,
            memory_mode="device_local",
            expected_pci_bdf=a.expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )
    resident = None
    gpu_ms = 0.0
    batches = 0
    cursor = a.start_window
    final_table = None
    try:
        resident = ResidentX369(
            handles,
            seed_packet,
            diagnostic=False,
            expected_shader_sha256=shader_rec["binary_sha256"],
            prior_credit=prior_credit,
            prior_windows=a.start_window,
            token_stream_max_windows=a.batch_windows,
        )
        t_active0 = time.perf_counter()
        deadline = t_active0 + a.minutes * 60.0 if a.minutes > 0 else float("inf")
        while cursor < end_limit:
            nxt = min(cursor + a.batch_windows, end_limit)
            is_last = (nxt >= end_limit) or (time.perf_counter() >= deadline)
            chunk = np.asarray(mm[cursor:nxt], dtype=np.uint32)
            res = resident.run_token_range(chunk, cursor, readback=is_last)
            gpu_ms += res["submit_to_fence_ms"]
            batches += 1
            cursor = nxt
            if is_last:
                final_table = res["outputs"][0]
                break
        active_seconds = time.perf_counter() - t_active0
    finally:
        if resident is not None:
            resident.close()
        handles.close()

    assert final_table is not None
    cum_path = a.output / "cumulative.u32"
    cum_path.write_bytes(final_table.astype("<u4", copy=False).tobytes())

    # Count actual transitions in [a.start_window..cursor) (fast vectorized check on memmap)
    sub_mm = mm[a.start_window:cursor]
    two_step = int(np.count_nonzero(sub_mm[:, 2] != 0xFFFFFFFF))
    new_windows = cursor - a.start_window
    new_transitions = new_windows + two_step

    verify_out = None
    if a.verify_parity:
        prior_arg = str(a.prior_table) if a.prior_table is not None else "-"
        raw = subprocess.check_output(
            [str(a.binary), "parallel-pbin-verify-range", str(a.pbin), str(a.start_window), str(cursor), prior_arg, str(cum_path)],
            text=True,
        )
        verify_out = json.loads(raw)

    commit_out = None
    eval_out = None
    if a.commit_checkpoint:
        ckpt_dir = a.output / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        raw = subprocess.check_output(
            [str(a.binary), "parallel-pbin-commit", str(a.pbin), a.corpus_id, str(cursor), str(cum_path), str(ckpt_dir), "10000000", "1000000000", "24"],
            text=True,
        )
        commit_out = json.loads(raw)
        if a.dev_pbin is not None:
            ckpt_file = ckpt_dir / commit_out["checkpoint"]
            eraw = subprocess.check_output(
                [str(a.binary), "parallel-pbin-eval", str(a.dev_pbin), a.corpus_id, str(ckpt_file), "10000000", "1000000000", "24"],
                text=True,
            )
            eval_out = json.loads(eraw)

    wall_seconds = time.perf_counter() - t_wall0
    summary = {
        "schema": "x369.resident-token-campaign.v1",
        "start_window": a.start_window,
        "end_window": cursor,
        "new_windows": new_windows,
        "new_transitions": new_transitions,
        "batches": batches,
        "batch_windows": a.batch_windows,
        "active_seconds": active_seconds,
        "wall_seconds": wall_seconds,
        "gpu_submit_to_fence_ms": gpu_ms,
        "active_transitions_per_second": new_transitions / active_seconds if active_seconds > 0 else 0.0,
        "wall_transitions_per_second": new_transitions / wall_seconds if wall_seconds > 0 else 0.0,
        "gpu_only_transitions_per_second": new_transitions / (gpu_ms / 1000.0) if gpu_ms > 0 else 0.0,
        "cumulative_sha256": hashlib.sha256(cum_path.read_bytes()).hexdigest(),
        "verify": verify_out,
        "commit": commit_out,
        "dev_eval": eval_out,
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
