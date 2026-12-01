# External teacher transport into the single LILA/DASHI network — P0

Original Leech-LILA: Anatolii Kornienko (10.5281/zenodo.18784424).
DASHI/369 extensions retain original attribution; Stanford Hazy Research,
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
is a functional hidden-state transport donor, not a KV-cache theorem.
Procrustes, knowledge distillation, relational distillation and JEPA are
prior art. No new TOE or universal-representation result is asserted.

## Coarse completion cut

Keep existing native C2 AR and C3 block-federated registrations immutable.
Teacher is a separate frozen producer, student is the same LeechGPT.
One teacher at a time; never require a large teacher and student in 8GB VRAM
together. Capture bounded, source-revision/tokenizer/precision-bound shards
on local gfx803 or a user-authorized larger GPU. No CI, no automatic remote
inference or uploads of private corpus. 90-second checkpointed children,
progress/rate/ETA, atomic receipts, train/dev/heldout group separation.
Teacher license and teacher artifact digest are admission fields.

Existing owners: x369_p0_active, x369_p0_learner, train_lila_dense_gpu_smoke
(original optimizer/checkpoints/sampler), x369_geometric_learning
(forward-only route credit), x369_kv_fit (fit-only reference),
x369_kv_segment_codec (exact residual archive), models/x369_fibre_attention
(direct fibre/moment), x369_exact_operator_transport and
audit_x369_ordered_signed_task.gram (six triad Gram coordinates);
DASHI master scripts/cross_model_alignment.py already fits train-only
PCA/Procrustes. Do not confuse local triad Gram (sign-blind) with global
sample Gram or infer a unique signed state from either.

### P0.0 — implemented objective owner, not registered end-to-end yet
scripts/x369_teacher_geometry.py adds fit-only rank-matched chart baseline,
shared-coordinate transport, explicit signed residual, local sample Gram,
reuse of triad Gram, and differentiable objective on actual LeechGPT
forward. Same-tokenizer optional top-k plus complement KL preserves mass;
it is coarsened KL, not exact full-vocabulary KL. Different tokenizers:
teacher-generated text retokenized with original student tokenizer for CE,
plus hidden anchors at matched causal UTF-8 prefix boundaries. Never
compare token IDs or logits across unmatched vocabularies. Fit charts
on train only; frozen during evaluation. Chart cycle closure for one shared
carrier is algebraic by construction, so compare independent pairwise
maps and functional heldout consumers too.

### P0.1 — teacher acquisition and native registration
Use Qwen3-0.6B as first open-weight feasibility donor (not SOTA claim),
then larger Qwen/GLM/Llama chosen by license, capability, actual native
loadability. GLM large checkpoints exceed 8GB; prefer local sequential
quantized teacher extraction where feasible, or separately provisioned
GPU. Quantized inference is a distinct teacher identity; do not silently
substitute. Store text responses, exact causal prefix hashes, chosen layer
and matched anchor offsets, optional hidden states and top-k probability
mass. Bound per-shard bytes; atomic publish and resume cursor. Integrate
objective callback into a NEW active learner registration reusing sampler,
optimizer/RNG, immutable checkpoint and evaluation owner; do not alter old
source hashes. Add explicit weighted losses and ablations. Forward-only
arm needs teacher-aware objective in candidate accept/reject and
derivative owners; CE-only credit is not equivalent to teacher credit.
Keep ordinary train/resume/generate functional independently.

### P0.2 — structured geometry tournament
Dense orthogonal baseline vs C3 orbit actions, signed ternary carrier and
E8 frame actions using existing constructions. Fit signed residual as
needed; measure coordinate and functional error, independent inverse and
triangle defects, held-out retrieval and generation. No promotion from
Gram match to consumer equivalence. Include shuffled, random, unrelated
teacher, identical-seed and matched-training controls. Separate externally
learned structure from imposed prior; TOE connection is hypothesis and
candidate structural model, not validation of physical truth.

### P0.3 — cache / memory
Compare conventional KV, existing exact archive, fibre direct attention,
and learned moment consumer on same student checkpoints. Distill teacher
attention output on matched causal histories before attempting raw
cross-model K/V coordinates. Q/K maps must preserve scaled bilinear scores
(invertible paired dual maps or validated common subspace), V map must
weld to output projection; account for RoPE, layer/head topology, GQA/MLA,
positions and masking. Different tokenizer lengths prohibit naive KV copy.
Preserve signed residual, including distinct-history collisions. Measure
real device allocation incl. residual + metadata, prefill/decode time,
context-length scaling, output/logit error and retrieval/generation. Exact
factorization may avoid dense K/V without eliminating history storage.
Moment compression is approximate unless separately proven. No universal
cache-free or speed claim.

### P0.4 — acceptance
Matched CE-only vs response distillation vs Gram vs chart/signed residual
vs combined, same warm starting checkpoint and admitted corpus; report
fixed dev perplexity, actual heldout once after selection, generation,
formal tasks, coverage, teacher extraction cost, memory/latency, teacher
free inference. Run native gfx803; no CI. New teacher module and tests
source-written only; actual external teacher extraction, P0 registered
integration, structured transport and native measurements remain open.
