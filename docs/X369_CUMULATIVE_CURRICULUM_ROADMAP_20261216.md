# X369 Cumulative Curriculum & GPU Runtime Roadmap (2026-12-16)

## Goal
Train **one cumulative LILA model** (`history-v1` / `weld-model`) at high throughput (`~700k tok/s` class on GPU discovery/replay) across a progressive language → blended reasoning → formal proof curriculum, with cycle-free GPU generation.

## Tasks
1. **Task 1 — Cumulative `history-v1` Scaling (`stream_local`)**
   - Remove the `old_mass * 4096` per-hub-fibre penalty in `dashiCORE/native_fourier/src/x369_event_memory.rs` (`stream_local`) so incremental shard merges pay only for genuine delta work (`new_mass` / `affected_fibres`), enabling `1M`-window+ cumulative shard ingestion into one persistent checkpoint.
   - Verify via `cargo test` and `dashiCORE` host acceptance gate (`46/46`).

2. **Task 2 — GPU Lowering & Cycle-Free Long-Form Generation**
   - Lower `x369_context_rollout` (`a3c88cc9` cycle-escape) and `x369_context_residual` (`1ab52b03`) into GLSL/Vulkan (`x369_ternary_weld_generation.comp` / `ResidentX369`) or equivalent GPU-resident rollout-relative next-token selection so long-form runtime generation avoids limit cycles while keeping high runtime `tok/s`.
   - Verify native CPU/GPU parity and 4,096-token generation quality.

3. **Task 3 — Progressive Multi-Domain Cumulative Curriculum (One Model)**
   - **Stage 1 — Language Base (Completed)**: TinyStories warmup (`base_ts` + `ext1` + `ext2`, `44.59%` dev exact; `15m` one-shot throughput benchmark at `691.3k` mean / `748.0k` peak exec-only tok/s).
   - **Stage 2 — Blended Mid-Training (~75% Reasoning / ~25% Language Replay)**:
     - Mix `nvidia/OpenMathReasoning` (`cot` shard(s)) and `nvidia/Nemotron-Math-Proofs-v1` (`lean.jsonl` slice) with `TinyStoriesV2-GPT4-train` replay on the shared `vocab/e8_morpheme_.model` (`vocab=2048` byte-fallback) chart, staged under `/var/tmp`.
   - **Stage 3 — Reasoning & Formal Proof Focus (~95% Proofs & Math / ~5% Language Replay)**:
     - Tilt ratio to `dashi_agda` + `dashi_lean4` (`36,611` unique files) + `nvidia/Nemotron-Math-Proofs-v1` with a `5%` TinyStories replay slice to prevent reading-fluency forgetting.
   - **Verification**: Evaluate cumulative checkpoint on TinyStories dev, proof dev, and 1,024–4,096 token GPU generation.
