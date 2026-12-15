# X369 P0 — unified geometric forward-only block/federated learner (30 Nov 2026)

## Controlling disposition
Keep our working recovered DASHI/LILA network and its accepted native
0df360a run, stable 3e-5 branch and expanded ordinary corpus immutable.
No original model rerun or mathematical release prerequisite.
The next geometric network is coherent C3, not a relabelled C2 receipt.
Use an authentic already fitted coherent R4 language checkpoint if available
(restore through existing x369_p0_recover/R4 source owner); otherwise use
our explicit chosen compatible recovered or trained C2 language weights
and original clone_c2_with_zero_c3_residual. Preserve C2 sign channel,
caps, scales and learned tensors. Zero C3 residual is a same-function
starting point, NOT learned C3. Actual C3 coordinate updates must be
observed; typed semantic C3/C3²/E8 identification remains separate.

Attribution: original Leech-LILA Anatolii Kornienko (DOI
10.5281/zenodo.18784424); Dust Dahal/Mandal/Gülbahar/Vegesna; DASHI
source formalism and extensions. Coordinate search below is not literal
Dust; no borrowed performance claim.

## Existing owners audited (not new abstract theory)
Leech PR #4 7a94a79: native selected-expert worker, multiworker
coordinator, source subset executor, exact JQ1/HMAC session, local
selected baseline, original Dust comparison and teacher-free ABBA.
Leech #5 previous 8d3f437: R4 zero residual and fitted replay,
trialectic_wave_prior wave3/unwave3, actual relative-score cancellation,
finite design rank/transport, phase/reynolds residual and route patch,
P0 recovery and bounded cadence. Master DASHI
ConsumerDescentMinimalObserverExact, ConsumerFibreRepairExact,
DustFinitePopulationCovarianceExact (PR1265), LILAForwardOnlyDustAdapter,
FederatedStreamingBlockRefinementFiniteExact (SBD01–04);
#1550 X369R4SharedScoreConsumerWeldExact,
X369PuncturedPairRouteConsumerExact and composite feature metric.
Original November14 restricted 8-step Dust test slower than AdamW
(75.00 vs43.19s), smaller allocator memory (238.6 vs277.5MB),
less CE gain (.000031 vs .016925); no full optimizer superiority.
Same-card staging historically 10.4% slower, local federation contracts
24/24 reported; no physical network performance from that.
Do not repeat those tests as if new progress.

## Coarse solve / executable weld
G1: source C2 -> C3 zero residual, native initial logits/hidden/history
equality, actual fitted C3 accepted directly; no arbitrary dense fallback.
G2: fixed deterministic eval graph, full prefix as sufficient observer
for every same-boundary suffix perturbation. One prefix, baseline suffix,
two signed direction probes, chosen replay = p+4(L-p) block calls vs 4L.
Exact untied head CE credit (P-Y)^T H/N, no AD; resonance objective is
independent of untied head at fixed hidden. Source relative score gauge
means skip activation-only half of new C3 head; full signed/DC triad
chart, alternate C3 relation and other affine/vector parameter blocks,
late layers first. Fit-objective nonincrease gate, no dev selection.
This is a restricted coordinate optimizer, not full gradient recovery;
embeddings/position/final-norm updates not covered by this no-AD path.
No equivalence to original dropout/STE training: both new controls use
eval-mode deterministic graph. Coordinate step can reject every probe;
nonincrease on one fit batch is not convergence or generalization.
G3: actual block masked denoising objective, no new token vocabulary:
zero input embeddings at masked sites, original pos embedding retained,
random mask count from explicit level, true same-position CE only masked
tokens + existing resonance. Causal committed prefix cannot attend to
candidate block; candidate positions attend to prefix and entire block.
Per-layer actual selected expert history fans out independently from
the same committed prefix history to every candidate position; one
batched source step for all block positions. Candidate histories are
not committed to prefix and are discarded only for this explicitly
specified consumer. No arbitrary AR history equivalence claim.
Reverse confidence-guided absorbing-mask refinement commits a positive
number of sites per round until zero, never re-masks. Each round
recomputes from current revision, no stale cache. This is a trained
objective when run, not yet a trained diffusion checkpoint or a general
stochastic reverse kernel/contraction result. Masked exp(CE) is NOT AR PPL.
G4: same-card two or more independent expert module instances, each owns
disjoint FFNs/transitions + orientation, source retains all route weights
and inactive histories. Actual entire AR/block rollout and multi-round
block refinement comparison, original per-expert grouping/reduction,
source owner retains history and decides next revision. Logical local
in-process owners, not independent OS processes or network transport.
No distributed optimizer, no real interhost latency claim. Source and
workers both resident for parity measurement; do not infer production
VRAM from duplicated reference. Snapshot workers only for frozen weights.
Next same-card separate-process TCP via existing PR4 owner, then
explicit heterogeneous CPU/GPU workers, then physical remote if useful.
No requirement for two physical cards for initial correctness tests.

## Implemented source
models/model.py opt-in block attention, masked embeddings, common-prefix
expert branch; ordinary AR default preserved.
scripts/x369_geometric_learning.py: prefix/suffix factor, exact CE head,
C3 coordinate search, masked objective and multi-round refinement.
scripts/x369_local_geometric_federation.py: source-selected ownership,
independent local worker modules, whole rollout and refinement probe.
scripts/x369_geometric_p0.py: integrated coherent C3 warm trainer,
geometric no-AD or AdamW comparison, immutable checkpoint/receipt chain,
deterministic absolute sampler and corruption schedule, AdamW optimizer/RNG
restore, no-AD state/RNG restore, native initial C3 and prefix factorization
checks, sharded eval, generation and same-card federation.
tests/test_x369_geometric_p0.py: tiny CPU source fixtures for transplant,
prefix/suffix, analytic head vs autograd oracle, masked-label isolation,
prefix-history boundary, finite refinement, no-backward and partitioned
round parity. Committed unrun. New Agda module
DASHI/Cognition/PNF/X369ForwardOnlyBlockRefinementExact.agda (#1550
68c48c0) consumes existing prefix consumer sufficient law and records
scaled C3 inverse, outer product addition, finite first-site count
decrease/termination (not all confidence-ranked transitions). Kernel unrun.
Independent local SymPy/finite checks 7/7 (3 inverse, Gram, distributivity,
block work, finite schedule for n=1..256 rounds=1..64). Not repo tests.

## Native use (new source only, no old registration modification)
Create new private active-v1 spec with source_head FULL CURRENT CLEAN HEAD,
teacher actual SHA-pinned chosen language checkpoint (full model, not
arithmetic grokking delta), config/tokenizer/train_ids/dev_ids actual SHA,
warm, student for guarded or deployed for pure, all_active, lambda_geo
explicit as before, seed and budget, proposed 3e-5 working rate. Preserve
the old registered spec and run. New objective/optimizer means new
registration, no historical optimizer continuation claim. Short fit/dev
windows and 1–2 steps per chunk initially, same source/dataset/order
for comparison. Never open heldout for tuning.

One command per bounded child, use original gfx803 environment:
```sh
# New C3 AR geometric branch, first actual fit update:
timeout 90s python -m scripts.x369_geometric_p0 train --spec "$NEW_SPEC" --output "$C3_AR" --objective ar --method geometric
# Same flags for evaluation; one bounded dev shard per invocation:
timeout 90s python -m scripts.x369_geometric_p0 eval --spec "$NEW_SPEC" --output "$C3_AR" --objective ar --method geometric
# Block denoising, separate new registered run from SAME donor:
timeout 90s python -m scripts.x369_geometric_p0 train --spec "$NEW_SPEC" --output "$C3_BLOCK" --objective block --method geometric --prefix 32 --rounds 4
timeout 90s python -m scripts.x369_geometric_p0 generate --spec "$NEW_SPEC" --output "$C3_BLOCK" --objective block --method geometric --prefix 32 --rounds 4 --prompt 'The next theorem is' --max-tokens 8
timeout 90s python -m scripts.x369_geometric_p0 federation --spec "$NEW_SPEC" --output "$C3_BLOCK" --objective block --method geometric --prefix 32 --rounds 4 --workers 2
```
For each objective keep all registration flags unchanged (including
sigma, prefix, rounds, eval_rows). Eval can create baseline registration
before training; repeat until complete=true. After each train chunk
check committed step, repeat to resume. Do not advance past a desired
evaluation checkpoint until its full dev shard receipt is complete.
New AdamW comparison: separate output with --method adamw, same donor,
objective, rows/seed and schedule; compare CE change per wall time and
actual input/target work, not just steps. Block masked exp(CE) separate,
compare AR vs block on same fixed completion tasks, measured wall clock,
completed tokens, quality and memory. Single native GPU processes run
sequentially, same-card instances within federation probe; no concurrent
training jobs competing with memory. For 90s timeout preserve orphan
checkpoint/receipt, inspect rather than overwrite. Actual native
resource/quality measurements and runtime defects remain unknown.

## Remaining exact welds / acceptance (whole path, not another theorem gate)
W1 source: native default AR parity after new optional model args,
initial C3 exact probe, actual nonzero learned relational residual
and held-out independent typed action; restore authentic fitted
C3 language checkpoint if present. C3²/E8 and previous arithmetic
grokking learned operators require explicit same-function transport
with retained residual, not arbitrary weight reassignment.
W2 forward-only: verify actual head credit vs AD for same hidden/labels,
cached suffix vs original full on actual masks and routes, strict
gate/residual and error enclosures from prior R4 proof, then use
low-rank source activation/design basis plus retained complement,
batched probes and local affine exact credit where admitted. Full
hidden/embedding/position updates, high dimensional coordinate
coverage, time/energy/quality advantage and native resume parity open.
No generic nonlinear consumer quotient from Fourier magnitudes.
W3 diffusion: verify mask nonleak and prefix branch state actual
native, train actual weights, evaluate block quality/round count.
Next exact committed prefix KV + history reuse across rounds only
with full bidirectional block mask and no cache contamination;
actual current implementation recomputes prefix per refinement round.
Finite absorbing termination is not convergence of asynchronous
remasking, does not guarantee good generated tokens.
W4 federation: same-card owned instance parity and memory, existing
authenticated TCP protocol on same GPU processes, versioned immutable
parameter/round/position IDs and exact source rejoin, persistent
ack/commit/retry and failure recovery. Use existing SBD01–04 proofs
not new abstract scheduler. Worker local learning and weight-update
aggregation not implemented. CPU/GPU mixed device numerical residual
and matched resource economics after local correctness.
W5 quality/resource: sustained same-domain learning on actual expanded
Agda/mixed corpus, cached AR path remains operational; forward-only
vs AdamW and block vs AR on matched completion tasks, warmed ABBA
teacher-free/reference original when useful not a prerequisite.
Local 90s bounded tests and actual native run, no CI, no release
promotion. Do not block current stable AR training while testing new
lane. No new native run or regression/kernel acceptance here.
