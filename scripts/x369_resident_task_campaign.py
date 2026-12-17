"""Experimental population search. Evaluation is excluded from selection coverage.
The model bank contains survivors of the last batch only. It cannot be
used as a cumulative TaskArchitecture credit checkpoint.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

TASK_MODEL_STRIDE = 64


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


def make_seed_models(rng: np.random.Generator, count: int, width: int, lex_w: int, vocab: int, experts: int) -> np.ndarray:
    models = np.zeros((count, TASK_MODEL_STRIDE), dtype=np.uint32)
    for m in range(count):
        models[m, 0] = width
        models[m, 1] = lex_w
        models[m, 2] = vocab
        models[m, 3] = experts
        models[m, 4] = int(rng.integers(0, width))
        models[m, 5] = int(rng.integers(0, lex_w))
        for e in range(experts):
            eb = 6 + e * 10
            trits = rng.integers(-1, 2, size=7, dtype=np.int32)
            models[m, eb:eb + 7] = trits.view(np.uint32)
            models[m, eb + 7] = int(rng.integers(0, lex_w))
            models[m, eb + 8] = int(rng.integers(0, width))
            models[m, eb + 9] = int(rng.integers(0, width))
        models[m, 46] = np.int32(rng.integers(-1, 2)).view(np.uint32)
        models[m, 47] = np.int32(rng.choice([-1, 1])).view(np.uint32)
        for d in range(lex_w):
            models[m, 48 + d] = d if m == 0 else int(rng.integers(0, width))
    return models


def mutate_from_bank(rng: np.random.Generator, bank: np.ndarray, total: int, width: int, lex_w: int, experts: int) -> np.ndarray:
    out = np.zeros((total, TASK_MODEL_STRIDE), dtype=np.uint32)
    k = bank.shape[0]
    out[:k] = bank
    for m in range(k, total):
        parent = bank[int(rng.integers(0, k))].copy()
        mode = int(rng.integers(0, 4))
        if mode == 0:
            e = int(rng.integers(0, experts))
            eb = 6 + e * 10
            j = int(rng.integers(0, 7))
            parent[eb + j] = np.int32(rng.integers(-1, 2)).view(np.uint32)
        elif mode == 1:
            e = int(rng.integers(0, experts))
            eb = 6 + e * 10
            parent[eb + 7] = int(rng.integers(0, lex_w))
            parent[eb + 8] = int(rng.integers(0, width))
            parent[eb + 9] = int(rng.integers(0, width))
        elif mode == 2:
            parent[4] = int(rng.integers(0, width))
            parent[5] = int(rng.integers(0, lex_w))
        else:
            d = int(rng.integers(0, lex_w))
            parent[48 + d] = int(rng.integers(0, width))
            if rng.random() < 0.3:
                parent[46] = np.int32(rng.integers(-1, 2)).view(np.uint32)
                parent[47] = np.int32(rng.choice([-1, 1])).view(np.uint32)
        out[m] = parent
    return out


def coverage(total, length, batch, rounds, models, wall):
    """Count positions, never infer distinct source identities from positions."""
    if min(total, length - 1, batch, rounds, models, wall) <= 0:
        raise ValueError("empty campaign or invalid duration")
    batches = (total + batch - 1) // batch
    cycles, tail = divmod(rounds, batches)
    visits = (cycles * total + min(tail * batch, total)) * (length - 1)
    positions = min(total * (length - 1), visits)
    return dict(selection_positions=positions, replay_positions=visits - positions,
                candidate_visits=models * visits, evaluation_positions=total * (length - 1),
                selection_positions_per_wall_second=positions / wall,
                distinct_source_transitions=None, cumulative_training_qualified=False)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--tokens", type=Path, required=True)
    p.add_argument("--dev-tokens", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--corpus-id", default=None)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--experts", type=int, default=4)
    p.add_argument("--models", type=int, default=128)
    p.add_argument("--bank-size", type=int, default=16)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--batch-windows", type=int, default=512)
    p.add_argument("--gen-steps", type=int, default=1024)
    p.add_argument("--seed", type=int, default=369)
    p.add_argument("--device-index", type=int, default=0)
    p.add_argument("--expected-pci-bdf", default="0000:01:00.0")
    a = p.parse_args()

    t_wall0 = time.perf_counter()
    if not (1 <= a.bank_size <= a.models and a.rounds > 0 and a.batch_windows > 0):
        p.error("invalid population, round count or batch size")
    sys.path.insert(0, str(a.core.resolve()))
    from gpu_dashi_h4_resident import ResidentTask
    from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles

    a.output.mkdir(parents=True, exist_ok=True)
    vocab, total_win, win_len, mm = read_tokens_memmap(a.tokens)
    lex_w = 1
    while 3 ** lex_w < vocab:
        lex_w += 1
    corpus_id = a.corpus_id
    digest = hashlib.sha256()
    with a.tokens.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    source_sha256 = digest.hexdigest()
    corpus_id = corpus_id or source_sha256
    rng = np.random.default_rng(a.seed)

    handles = create_vulkan_handles(
        VulkanDispatchConfig(
            device_index=a.device_index,
            memory_mode="device_local",
            expected_pci_bdf=a.expected_pci_bdf,
            queue_policy="graphics_compute_required",
        )
    )
    rt = None
    gpu_ms = 0.0
    total_eval_transitions = 0
    best_model = None
    gpu_dev_eval = None
    gpu_gen = None
    prompt_u32 = None
    try:
        rt = ResidentTask(handles, win_len=win_len, max_batch_windows=a.batch_windows,
                          max_models=a.models, max_gen_tokens=a.gen_steps)
        t_active0 = time.perf_counter()
        models = make_seed_models(rng, a.models, a.width, lex_w, vocab, a.experts)
        n_batches = (total_win + a.batch_windows - 1) // a.batch_windows
        for r in range(a.rounds):
            b_idx = r % n_batches
            s = b_idx * a.batch_windows
            e = min(s + a.batch_windows, total_win)
            chunk = mm["tokens"][s:e].astype(np.uint32)
            res = rt.eval_models(chunk, models, reset_cum=True, select_winner=True)
            gpu_ms += res["submit_to_fence_ms"]
            total_eval_transitions += (e - s) * (win_len - 1) * a.models
            cum = res["cum"]
            order = sorted(range(a.models), key=lambda i: (int(cum[i, 0]), int(cum[i, 1]), i))
            bank = models[order[:a.bank_size]]
            best_model = models[int(res["winner"][0])]
            if r + 1 < a.rounds:
                models = mutate_from_bank(rng, bank, a.models, a.width, lex_w, a.experts)

        full_wloss = 0
        full_tloss = 0
        single = best_model[None, :]
        for s in range(0, total_win, a.batch_windows):
            e = min(s + a.batch_windows, total_win)
            chunk = mm["tokens"][s:e].astype(np.uint32)
            res = rt.eval_models(chunk, single, reset_cum=True, select_winner=True)
            gpu_ms += res["submit_to_fence_ms"]
            full_wloss += int(res["winner"][1])
            full_tloss += int(res["winner"][2])
        active_seconds = time.perf_counter() - t_active0

        if a.dev_tokens is not None:
            _, dev_win, _, dev_mm = read_tokens_memmap(a.dev_tokens)
            dev_u32 = dev_mm["tokens"][:dev_win].astype(np.uint32)
            res_dev = rt.eval_models(dev_u32, single, reset_cum=True, select_winner=True)
            gpu_dev_eval = {
                "tokens": int(dev_win * (win_len - 1)),
                "exact_tokens": int(res_dev["winner"][3]),
                "whole_token_loss": int(res_dev["winner"][1]),
                "trit_loss": int(res_dev["winner"][2]),
                "submit_to_fence_ms": res_dev["submit_to_fence_ms"],
            }
            prompt_u32 = dev_u32[0, :16]
            gpu_gen = rt.generate(prompt_u32, best_model, a.gen_steps)
    finally:
        if rt is not None:
            rt.close()
        handles.close()

    assert best_model is not None
    transitions = total_win * (win_len - 1)
    model_bin = a.output / "task_model.bin"
    model_bin.write_bytes(best_model.astype("<u4").tobytes())
    ckpt_path = a.output / "task_model.x369"
    commit_out = json.loads(subprocess.check_output(
        [str(a.binary), "task-commit", corpus_id, str(total_win), str(transitions),
         str(full_wloss), str(full_tloss), str(model_bin), str(ckpt_path)], text=True))

    rust_dev_eval = None
    gen_verify = None
    if a.dev_tokens is not None:
        rust_dev_eval = json.loads(subprocess.check_output(
            [str(a.binary), "task-eval", str(a.dev_tokens), corpus_id, str(ckpt_path)], text=True))
        assert gpu_dev_eval is not None
        rust_dev_eval["task_parity"] = (
            rust_dev_eval["tokens"] == gpu_dev_eval["tokens"] and
            rust_dev_eval["exact_tokens"] == gpu_dev_eval["exact_tokens"] and
            rust_dev_eval["whole_token_loss"] == gpu_dev_eval["whole_token_loss"] and
            rust_dev_eval["trit_loss"] == gpu_dev_eval["trit_loss"]
        )
        gen_bin = a.output / "task_gen.bin"
        gen_bin.write_bytes(gpu_gen["tokens"].astype("<u4").tobytes())
        prompt_csv = ",".join(str(int(x)) for x in prompt_u32)
        gen_verify = json.loads(subprocess.check_output(
            [str(a.binary), "task-gen-verify", corpus_id, str(ckpt_path), prompt_csv, str(gen_bin)], text=True))
        gen_verify["submit_to_fence_ms"] = gpu_gen["submit_to_fence_ms"]
        gen_verify["gen_tok_per_s"] = gpu_gen["gen_tok_per_s"]

    wall_seconds = time.perf_counter() - t_wall0
    counts = coverage(total_win, win_len, a.batch_windows, a.rounds, a.models, wall_seconds)
    if counts["candidate_visits"] != total_eval_transitions:
        raise RuntimeError("candidate work accounting mismatch")
    summary = {
        **counts,
        "source_sha256": source_sha256,
        "objective": "experimental_population_last_batch",
        "batch_windows": a.batch_windows,
        "schema": "x369.resident-task-campaign.v2",
        "width": a.width,
        "lexical_width": lex_w,
        "experts": a.experts,
        "windows": total_win,
        "corpus_transitions": transitions,
        "rounds": a.rounds,
        "models_per_round": a.models,
        "active_seconds": active_seconds,
        "wall_seconds": wall_seconds,
        "gpu_submit_to_fence_ms": gpu_ms,
        "candidate_transitions_per_second": total_eval_transitions / active_seconds,
        "commit": commit_out,
        "gpu_dev_eval": gpu_dev_eval,
        "rust_dev_eval": rust_dev_eval,
        "task_gen": gen_verify,
    }
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
