"""GPU-resident H4.5 per-(route, digit) coupled ternary campaign + H4.8 gen."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np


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


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--dev-tokens", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus-id", default=None)
    p.add_argument("--batch-windows", type=int, default=4096)
    p.add_argument("--max-windows", type=int, default=0)
    p.add_argument("--gen-steps", type=int, default=1024)
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    a = p.parse_args()

    sys.path.insert(0, str(a.core.resolve()))
    from gpu_dashi_h4_resident import ResidentH45
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles

    a.output.mkdir(parents=True, exist_ok=True)
    vocab, total_win, win_len, mm = read_tokens_memmap(a.tokens)
    digits = 1
    while 3 ** digits < vocab:
        digits += 1
    corpus_id = a.corpus_id or hashlib.sha256(a.tokens.read_bytes()[:4096]).hexdigest()
    end_limit = total_win if a.max_windows <= 0 else min(total_win, a.max_windows)

    t_wall0 = time.perf_counter()
    handles = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=a.device_index,
            memory_mode="device_local",
            expected_pci_bdf=a.expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )
    h45 = None
    gpu_ms = 0.0
    batches = 0
    cursor = 0
    winner = None
    gpu_dev_eval = None
    gpu_gen = None
    prompt_u32 = None
    try:
        h45 = ResidentH45(handles, digits=digits, win_len=win_len, max_batch_windows=a.batch_windows)
        t_active0 = time.perf_counter()
        deadline = t_active0 + a.minutes * 60.0 if a.minutes > 0 else float("inf")
        while cursor < end_limit:
            nxt = min(cursor + a.batch_windows, end_limit)
            is_last = (nxt >= end_limit) or (time.perf_counter() >= deadline)
            chunk = mm["tokens"][cursor:nxt].astype(np.uint32)
            res = h45.run_windows(chunk, cursor, select_winner=is_last)
            gpu_ms += res["submit_to_fence_ms"]
            batches += 1
            cursor = nxt
            if is_last:
                winner = res["winner"]
                break
        active_seconds = time.perf_counter() - t_active0

        if a.dev_tokens is not None:
            _, dev_win, _, dev_mm = read_tokens_memmap(a.dev_tokens)
            dev_u32 = dev_mm["tokens"][:dev_win].astype(np.uint32)
            gpu_dev_eval = h45.eval_windows(dev_u32, winner)
            prompt_u32 = dev_u32[0, :16]
            gpu_gen = h45.generate(prompt_u32, winner, a.gen_steps, vocab)
    finally:
        if h45 is not None:
            h45.close()
        handles.close()

    assert winner is not None
    transitions = cursor * (win_len - 1)
    best_q_bin = a.output / "h45_best_q.bin"
    best_q_bin.write_bytes(winner.astype("<u4").tobytes())
    ckpt_path = a.output / "h45_model.x369"
    commit_out = json.loads(subprocess.check_output(
        [str(a.binary), "h45-commit", corpus_id, str(vocab), str(cursor),
         str(transitions), str(best_q_bin), str(ckpt_path)], text=True))

    rust_dev_eval = None
    gen_verify = None
    if a.dev_tokens is not None:
        rust_dev_eval = json.loads(subprocess.check_output(
            [str(a.binary), "h45-eval", str(a.dev_tokens), corpus_id, str(ckpt_path)], text=True))
        assert gpu_dev_eval is not None
        eval_parity = (
            rust_dev_eval["tokens"] == gpu_dev_eval["tokens"] and
            rust_dev_eval["exact_tokens"] == gpu_dev_eval["exact_tokens"] and
            rust_dev_eval["whole_token_loss"] == gpu_dev_eval["whole_token_loss"] and
            rust_dev_eval["trit_loss"] == gpu_dev_eval["trit_loss"]
        )
        rust_dev_eval["eval_parity"] = eval_parity
        gen_bin = a.output / "h45_gen.bin"
        gen_bin.write_bytes(gpu_gen["tokens"].astype("<u4").tobytes())
        prompt_csv = ",".join(str(int(x)) for x in prompt_u32)
        gen_verify = json.loads(subprocess.check_output(
            [str(a.binary), "h45-gen-verify", corpus_id, str(ckpt_path), prompt_csv, str(gen_bin)], text=True))
        gen_verify["submit_to_fence_ms"] = gpu_gen["submit_to_fence_ms"]
        gen_verify["gen_tok_per_s"] = gpu_gen["gen_tok_per_s"]

    wall_seconds = time.perf_counter() - t_wall0
    summary = {
        "schema": "x369.resident-h45-campaign.v1",
        "windows": cursor,
        "transitions": transitions,
        "batches": batches,
        "active_seconds": active_seconds,
        "wall_seconds": wall_seconds,
        "gpu_submit_to_fence_ms": gpu_ms,
        "active_transitions_per_second": transitions / active_seconds,
        "wall_transitions_per_second": transitions / wall_seconds,
        "gpu_only_transitions_per_second": transitions / (gpu_ms / 1000.0),
        "commit": commit_out,
        "gpu_dev_eval": gpu_dev_eval,
        "rust_dev_eval": rust_dev_eval,
        "h48_gen": gen_verify,
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
