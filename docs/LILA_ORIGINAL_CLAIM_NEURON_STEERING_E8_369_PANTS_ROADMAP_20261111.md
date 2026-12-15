# LILA original geometry claim, LLM-guided neuron steering, E8→369/pants and delivery cut

**11 November 2026.** Source/claim audit and corrected research roadmap for
LeechTransformer PR #4 and the existing DASHI Agda PR #1442.

## Correction: the original LILA claim is explicitly geometric superiority

The original Leech-LILA README (Anatolii Kornienko,
DOI 10.5281/zenodo.18784424, AGPL-3.0-or-later) **does explicitly claim**
that a frozen Leech-inspired orthogonal kernel / Leech regularisation
improves transformer efficiency and quality; it advertises TinyStories
compression results, a 20-million-parameter model, 22x compression,
0.129 bits/character and 5–6x benefit over conventional transformers.
Those are **original-author claims**, not something to delete or
retroactively paraphrase as only a consumer-relative network proposal.
They are not independently reproduced by our 384D checkpoint tests.

The authentic saved 12-layer/384D/8-head dense checkpoint has
`lambda_geo=0`, optional resonator unattached, and the core
`generate_leech_kernel(24)` matrix is QR-generated and orthogonal,
applied identically to Q and K. For the ordinary non-rotated dot-product
attention path in exact arithmetic:

```
      (QW)(KW)^T = Q(WW^T)K^T = QK^T
```

Hence the **shared orthogonal Q/K rotation alone** is an
attention-logit gauge and cannot intrinsically improve those
logits relative to the same model weights. This is a concrete
falsifiable *subclaim*, not a dismissal of the original paper's
reported phenomena: separate regularisation, learning dynamics,
random seed, initialisation, resonance bias, dataset processing or
training schedule can have real effects. Investigate each with
actual source-matched arms. Do not call a QR matrix a genuine
Leech-lattice automorphism without membership/action evidence.
The absence of geometry activation in this exact checkpoint
means the 200-step smoke did NOT test the original claimed
regularisation effect.

**Required original-claim replication dossier, first-class P0:**
1. Reconstruct the original author's stated TinyStories and FineWeb-edu
   dataset split, tokenizer, model version, checkpoint, training steps,
   geometry/resonator configuration, metric definition (especially
   bits/character versus next-token CE), sampling and code/commit
   provenance. Do not convert to a new metric without declaring the
   change. Separate reported from independently reproduced results.
2. Controlled **gauge-only** comparison of Q/K attention logits at
   the actual forward and with the shared transform disabled or
   replaced by identity, using original weights and identical input.
   Probe attention and logits for dropout, implementation and FP
   effects. Predict equality modulo roundoff for a shared orthogonal
   transform, not improved expressivity.
3. Direct source-original **geometry-on versus off** training: same
   starting model, token rows, seeds, optimiser, FLOPs budget,
   identical character/token accounting, `lambda_geo=0`
   versus original claimed nonzero value(s); independent
   tests of `use_resonator`, QR/shared-kernel, lattice-grounded
   E8 roots, genuine Leech lattice/coding priors, and matched
   random/learnable orthogonal matrices.
4. Held-out CE, bits-per-character, reasoning/semantic intervention,
   data efficiency, parameter/FLOP/active compute, and confidence
   intervals over multiple seeds. Preregister the primary claim
   and negative controls to avoid post hoc promotion.
5. Accept an actual original-claim advantage **only** when
   the original metric and a genuinely matched conventional
   architecture are reproduced on held-out data.

## LLM-driven neuron steering is a distinct P0 experimental lane

LLM-guided **proposal**, not LLM-certified evidence: a
separately identified proposal model chooses candidate target
concepts, token spans, layers and neuron/direction hypotheses
from a **discovery** split. A fixed independent evaluator scores
the resulting *actual LILA* model on a disjoint assessment
split, not the proposal model's self-reported confidence.

Intervention operators on source-bound native LILA forward
activations (start with dense first, then C2):
- **single unit**: edit one coordinate of an explicitly recorded
  tensor after `blocks[i].ln2` or another precisely defined
  hook boundary; fixed additive `+α`, multiplicative gain
  `×γ` and ablation `0`, with matched norm controls.
- **direction**: source-concept contrastive activation difference
  or learned probe direction `d`, `h ↦ h + α d`;
  compare to random, permuted, equal-norm and shuffled-label
  directions and equally budgeted unguided searches.
- **conditional history**: jointly intervene on `(x,H)`
  only after an explicit history carrier is available; compare
  one-time stimulus, per-token and persistent interventions.
- **geometry-aligned**: compare 8D E8 root/reflection directions,
  24D Leech candidates, punctured-nine C2/C3 Fourier charts,
  and arbitrary equal-norm directions. The point is to
  **test** whether geometric steering generalises or requires
  fewer experiments, not to assign semantic meanings to roots.

For every proposed concept, record:
`proposal_model_id, proposal_prompt_hash, LILA_checkpoint_sha256,
 tokenizer_sha256, source_examples_hash, assessment_examples_hash,
 layer, hook_site, coordinate_or_direction_hash, intervention,
 α, seeds, matched_control_family, target_logit_difference,
 target_behavior_metric, off_target_delta, KL_to_base,
 heldout_CE_delta, runtime, peak_VRAM`.

**Causal acceptance:** interventions must change the targeted
behavior on independently labelled counterfactual prompts,
with nuisance robustness and acceptable off-target damage.
Measure both **necessity** (ablation) and **sufficiency**
(injection/activation patch) and handle prompt/order leakage.
Use paired prompt datasets with predeclared correct outcomes;
LLM-generated labels need human or independent-source validation.
A visually convincing output or one LLM judge score is not proof
of causal neuron meaning. Do not conflate a C2 activation
sign flip with dialectical opposition or ethical stance.

**Deliverables N1–N5:**
N1 exact checkpoint/activation provenance and safe hook inventory;
N2 fixed-proposal LLM candidate JSON and labelled discovery/test split;
N3 same-token intervention runner with no gradient-based
test-set tuning, control directions and dose-response;
N4 trained probe and off-target/necessity/sufficiency report;
N5 independent replication of best candidate on original
checkpoint and step-200 checkpoint, then separate C2 only
if scientifically useful.

## Existing Agda donors: E8 → 369, dialectic/trialectic, pants

These are **read in-repo existing source owners**, not newly
invented primitives and not automatically Golden-kernel-accepted
by this document. The cross-owner files often deliberately omit
`{-# OPTIONS --safe #-}` due to import closures.

| Owner | Exact source-backed reusable result | LILA bridge / obligation |
| --- | --- | --- |
| `DASHI/Reasoning/LeechE8PriorStrataBidiExact.agda` | E8 rank 8, 240 roots, 24=3×8, 384=48×8; distinguishes 8D lattice from eight punctured-plane points | choose genuine root candidate and typed source action; no '8=8' isometry |
| `DASHI/Reasoning/LeechPuncturedNineLearningBridgeExact.agda` | explicit eight nonzero `F3²` sites, antipode, distinct coefficient sign, Fourier chart | test selected neural site/chiral and sign actions separately |
| `DASHI/Reasoning/Leech369TrialecticWaveLearningArchitectureBidiExact.agda` | 384=16×24=128×3, C2/C3, directed channels, independent trialectic face | source-bound layer/activation-to-carrier interpretation |
| `DASHI/Reasoning/TrialecticBoundaryFaceNonfactorabilityExact.agda` | identical three dyadic edges can have distinct independent face; face cannot factor through the boundary | preserve explicit face evidence or residual in steering/composition |
| `DASHI/Reasoning/DialecticInvariantGeometry.agda` | thesis/antithesis predicate field with stance involution and invariant intersection | semantic observations must be typed predicates, never sign(activation) |
| `DASHI/Topology/TernaryCylinderPantsGeometryExact.agda` | finite radix-three refinement and a three-output 1→3 pants correspondence; no smooth TQFT | multi-context branch indexing and matching, not geometric physics |
| `DASHI/Reasoning/TernaryPantsSynthesisS3BridgeExact.agda` | recursive 27 synthesis cells, branch-slot ↔ TriTruth and exact S3 inverse transport | controlled context/order perturbations and branch-history tests |
| `DASHI/Reasoning/TypedHyperfabricPantsGluingBridgeExact.agda` | `HyperfabricPantsGluing` requires realized edge stalks and `InterfaceMatch`, equating proposition/capacity/phase (and other canonical interface fields) | steering/gluing only across source-typed compatible boundary channels |
| `DASHI/Reasoning/WavePantsBundleGluingAdapterExact.agda` | exact zero canonical transport residual, explicit phase-changed nonzero residual; **arbitrary bundle/sheaf gluing still false** | negative-control seam mismatch; never promote an arbitrary local-family weld |
| `DASHI/Reasoning/LeechJointStateConsumerQuotientExact.agda` | selected history is reconstructible under retained inactive state and consumer fibre-constancy | do not elide history/face if a downstream steering consumer observes it |

The architecture does **not** identify E8 root sign with semantic
contradiction, C3 cyclic order with a time evolution law, or
pair-of-pants finite-combinatorial glue with a smooth cobordism.
A typed BIDI seam must carry original model revision, layer,
activation and history coordinate, observation semantics,
selected branch, phase/action, face evidence, source provenance,
and a consumer-preserving admission check. The exact
`TypedHyperfabricPantsGluingBridgeExact` proves interface
admissibility for a constructed section; it explicitly does
NOT build a restructured hyperfabric or erase path memory.

### New bridge priorities (source-written roadmap, proof gates open)

**A1 — original learned-carrier interpretation:** explicit
`LeechGPT` layer tensor → typed 24D/8D chart and
`T³/T²* / T⁹` view, with exact dimensions, residual
coordinates, no silent non-isometric quotient.

**A2 — action-intervention commuting square:** for any chosen
Agda C2/C3/S3 action `g`, compare
`observe(steer(g · z))` and
`observe(g · steer(z))`, with explicit action
transport on target observations. Prove an implication
**conditional** on full source neural intertwining;
measure its error on saved real tensors. If the network
does not intertwine, record that failure as a result.

**A3 — pants/history source seam:** lift a selected
branch/historical state to actual `BranchChannel`,
construct `InterfaceMatch` with real source
revision/phase/face/history fields, perform the
actual gluing/reorganisation in a separate owner,
and prove selected-consumer preservation. A seam-only
certificate is not the completed operation.

**A4 — semantic steering non-descent:** use two
same-dyad/different-face contexts as a negative
control; a neuron selector trained on only pairwise
edges cannot be credited for a face-sensitive
semantic decision without retaining extra evidence.

**A5 — kernel/empirical correspondence:** Agda
2.9 acceptance of new/affected safe leaf modules,
source-to-theorem provenance, and tests with
real checkpoint/tensor hashes. Do NOT infer that
formal finite carrier laws guarantee behavioral
steering quality or LLM causality.

## Phased deliveries with independent gates

| Phase | Delivery | Measurable exit gate | Status |
| --- | --- | --- | --- |
| P0 | Prior DASHIg Leech-vs-plain modular benchmark | original source CSVs, two WDs, seed 0, 100% test acc both; no dominance | **PRELIM RUNS COMPLETED** |\n| P0 | Original Leech-LILA TinyStories/BPC claim and strict same-model gauge/resonance controls | original BPC/compression protocol, nonzero geometry and multi-seed original task | **PARTIAL PRIOR ART; ORIGINAL CLAIM OPEN** |
| P1 | Held-out original/step-200 dense checkpoint evaluation; expanded source-disjoint GPU training | honest test CE/BPC, sample efficiency, checkpoint identity | OPEN |
| P2 | LLM-driven neuron/direction steering with source-disjoint paired interventions | target improvement, random/unguided controls, necessity/sufficiency, off-target KL | NEW / OPEN |
| P3 | E8→369/C2/C3/S3 chart and typed semantic/pants bridge | real source tensor carriers, original-object equalities, mismatch negative controls | AGDA DONORS PRESENT / WELD OPEN |
| P4 | Signed/history C2 architecture rescue or decisive negative result | strict student CE <= matched dense or a distinct predeclared systems Pareto advantage | CURRENT CE NEGATIVE |
| P5 | Consumer-preserving compression and federated branch glue | complete encode/wire/decode/ACK cost and consumer semantics | PARTIAL |
| P6 | Source-bound Golden kernel and release | actual import-closure Agda check, same revision experiment/proof | OPEN |

**Already closed:** Original dense gfx803 bounded training smoke,
200/200 updates, real restart at 100, eight rehashed
checkpoints, 900.64/955.09 target tokens/s and peak
allocated 526.7 MiB. Source `verified_200.json`;
final checkpoint SHA256
`d3c720651c33cda32efda788e0fbd504c14aff5b5e9b62870148de0ad11b5a80`.
64 repeated token windows and `geo_regularizer_weight=0.0`
mean neither independent generalisation nor geometric
benefit was tested in that smoke.

**Acceptance order:** original LILA claim reproduction
and independent geometry-controlled evaluation have
precedence over all new geometry narrative. In parallel
instrument original-model neuron steering on trusted
saved activations and source-disjoint examples. Pull
Agda donor lemmas into those exact interfaces, not
another abstract numerical analogy. Only then
promote cross-context pants/consumer transport,
C2 geometry and federated end-to-end claims.

**Attribution:** Original LILA scientific claims and
neural source remain Kornienko's. Existing DASHI
finite theorems and topology belong to their recorded
authors; AGDA is not evidence of a neural benchmark.
The imported Schaka ROCm/TopK work is separately
owned. No fabricated new GPU run, model-quality gain,
neuron steering result or Agda kernel check is asserted.


## 11 November repository recovery: DASHIg already ran a partial Leech-vs-plain test

**Important correction to this roadmap's earlier 'OPEN' shorthand.**
The separate `chboishabba/DASHIg` repository already
**implemented and executed** a first Leech architectural-prior
comparison against a neutral ordinary transformer on modular
arithmetic/grokking. Do not mark this as a test that nobody
has tried. The original user suggestion to inspect
`FRACDASH`, `dashiQ`, `DASHIg` was correct:
`DASHIg` owns this exact experimental lane.
`FRACDASH` README concerns FRACTRAN/DASHI
translation and shard compression; `dashiQ` README
concerns quantum/MDL carriers. Neither is the source
of these Leech-language-model comparison receipts.

**Source/evidence owners, already present:**
- `DASHIg/phase2_validation/leech_modular_benchmark.py`:
  translated Leech 24D shared QR Q/K and
  configurable resonance, not the full original
  TinyStories LM; `DASHIg/phase2_validation/plain_modular_benchmark.py`:
  neutral `nn.MultiheadAttention` baseline.
- `DASHIg/leech_arch_ablation_prelim/mul_adamw_lambda_0/scan.csv`;
  `DASHIg/plain_baseline_prelim/scan.csv`;
  `DASHIg/derivative_comparison_prelim.csv`;
  `DASHIg/ROADMAP.md`, `GROKKING_TIME_RESCALING_NOTE.md`,
  `COMPACTIFIED_CONTEXT.md`, and
  `LILA_PHASE2_VALIDATION.md`.
- Actual benchmark: modular multiplication modulo 97,
  single seed 0, 30% of 97² pairs used to train,
  AdamW LR=0.001, 192D, 8 heads, 2 layers,
  FF multiplier 2, weight decay 0.22 and 0.30,
  reported model `lambda_geo=0` on Leech arm.
  Both trained to 100% **test accuracy**, not
  original paper TinyStories bits-per-character.
- Exact Leech `lambda_geo=0` saved `t50`:
  5060 / 6220 epochs (WD .22/.30), `t95`:
  5500 / 12500; final heldout test CE 0.010609 /
  0.011186. Plain transformer `t50`:
  4520 / 8320, `t95`: 6900 / 9300;
  test CE 0.005975 / 0.010468.
  At WD=.22, plain t50 earlier and Leech t95
  earlier; at WD=.30, Leech t50 earlier and
  plain t95 earlier. **No consistent Leech
  superiority even on timing.** Only two
  weight-decay points, one seed; both reach
  ceiling test accuracy.
- `DASHIg/derivative_comparison_prelim.csv` records
  mean normalized derivative peak about 1.069
  for Leech vs 1.271 for plain, two runs each.
  The plain onset/logistic fit MSE was slightly
  lower than Leech on this slice. Existing FFT
  checks found no distinctive Leech-only
  frequency signal.
- DASHIg itself explicitly marks its next
  `lambda_geo=1e-3` and full `0/1e-3/1e-2`
  architecture ladder as **not finished**,
  followed by optimizer/task/seed expansion.
  Its code comparison uses different attention
  implementations (manual attention versus
  `nn.MultiheadAttention`); a causally pure
  geometric-prior ablation requires a **same
  architecture/weights** gauge-on/off arm
  alongside these broader architecture controls.

**Status change:** 'Leech versus plain control
implemented and preliminary runs executed' is
**COMPLETE**, while 'faithful replication of
Kornienko's original TinyStories/22×/0.129 BPC
metrics' is still **UNVERIFIED**, and
'geometry-attributable superiority under a
complete multi-seed, matched, original-task
ablation' is still **OPEN**.
Reuse the existing DASHIg source matrices and
saved results rather than rerun them as if absent.
The current 200-step native GPU original-model
smoke is a separate checkpoint/resume result,
not a replacement for DASHIg's actual grokking
controls. Future comparison claims should cite
DASHIg's source-run receipt and preserve
different task/architecture/metric boundaries.

**Immediate shared maximum cut:**
1. Reconcile original paper/TinyStories BPC
   and compression definition with the existing
   `LeechTransformer` train logs; do not conflate
   token CE with BPC or compression rate.
2. Run the **unpaid** nonzero-`lambda_geo`
   representative band with the DASHIg
   control harness (or source-identical GPU
   port), preserving its existing baselines.
3. Make shared-Q/K on/off **within the same
   attention implementation** an independent
   symmetry-gauge negative control and measure
   resonance/non-gauge geometry separately.
4. Assess heldout source-disjoint TinyStories
   original-checkpoint results and geometry
   effects only after preserving tokenizer,
   character counts and same data/compute.

**User-origin and original-owner attribution:**
The first-party DASHIg architectural-prior
studies predate this roadmap; original
Leech-LILA neural claims belong to
Anatolii Kornienko. No new GPU test or
DASHIg run is claimed by this documentation.


## 11 November integrated grokking maximum cut: reuse dashifine Phase 1 and DASHIg Phase 2

The **original grokking programme is already empirical work**, not a hypothetical
LILA feature. Separate owners: `chboishabba/dashifine` Phase 1;
`chboishabba/DASHIg` Phase 2; `LeechTransformer` real LM and
GPU-native checkpoint research; `dashi_agda` formal carriers.

**Phase 1 source-confirmed:** `dashifine/GROKKING_TIME_RESCALING_NOTE.md`
records modular p=97 near-critical weight-decay band
`{0.20,0.22,0.24,0.25,0.30,0.35,0.40}`, rapid training
memorisation around `t_fit≈80`, delayed test generalisation,
curve collapse under `t/t50`, shared onset `t0≈0.8055*t50`,
and shared post-onset logistic fit MSE `≈0.000360` versus
per-run onset MSE `≈0.000351`. **Observed fitted family**,
not proof that the dynamics are universally one-dimensional,
metastable, or that `t95~1/weight_decay` is a theorem.

**Phase 2 source-confirmed:** `DASHIg` translated Leech modular
classifier and ordinary transformer both generalise perfectly on the
saved `p=97`, single-seed, two-weight-decay representative band
(`wd=0.22,0.30`), but neither dominates timing. Leech
`lambda_geo=0` onset ratio `c≈0.3893`; ordinary transformer
`c≈0.3397`; initial Leech `c≈0.3254`, compared to original
DASHI `c≈0.8055`. The tiny two-case FFT has no unique Leech
periodicity. Both derivative shapes are bell-like; normalized peaks
`1.06875` Leech vs `1.27125` plain, each averaging two cases.
Different attention implementations mean this is an **architecture
comparison**, not isolated proof of a Leech geometric mechanism.

**Already implemented** in `DASHIg`: `27_leech_grok_critical_scan.py`,
`29_leech_arch_ablation_prelim.py`,
`31_plain_baseline_prelim.py`, `33_logistic_derivative_analysis.py`,
`34_derivative_comparison_table.py`, and original-LILA log bridge
`35_lila_log_to_csv.py`, `36_lila_training_dynamics.py`,
`37_lila_delta_cone_analysis.py`, `38_lila_phase2_pipeline.sh`.
Use these rather than inventing another timing metric or runner.

**Actual remaining, precise gates:**

1. **GROK-P0 (unpaid):** finish existing same-band original
   `lambda_geo=1e-3` and `1e-2` geometric-penalty arms with
   matched plain baseline, then assess seeds and confidence bands.
   Do not repeat the completed `lambda_geo=0` or plain runs unless
   an independent matched-rerun question requires them.
2. **GROK-P1 (unpaid):** compare Leech versus plain on the
   *same attention implementation and initial parameters*, isolate
   the shared orthogonal gauge (expected attention-logit equivalence)
   from the actual geometric regularisation and structural priors.
   Include matched compute, data and dropout.
3. **GROK-P2 (unpaid):** add other weight decays, seeds, second
   optimiser and related modular task, testing whether the common
   logistic **shape** transfers while onset/timing change.
   Preserve `t10,t50,t95,t_fit,shared_c`, logistic-vs-Gompertz
   MSE, derivative shape and rank/condition metrics.
4. **LILA-P0 (unpaid):** use the now-working **gfx803 native**
   original-model checkpoint and real source-disjoint language data
   to test memorisation→generalisation transitions, not equate a
   repeated-64-window 200-step CE drop with grokking.
   Keep external original-author `340K/400K` logs as reported,
   separately sourced inputs rather than verified local experiments.
5. **LILA-P1 (unpaid):** link neuron-steering interventions to
   grokking stage: pre-escape, onset, rapid rise and post-generalisation;
   compare stable rank, condition number, neuron selectivity,
   bad-mode occupancy and independent heldout causal effects.
   Predict a temporal effect and preregister the direction;
   do not promote LLM-selected semantic directions without controls.
6. **AGDA-P1 (unpaid):** instantiate original learned neural
   trajectory/state and observables in the existing E8→369,
   trialectic-face, ternary pants/S3, typed interface/gluing and
   consumer-quotient carriers. Formalise a commuting observation and
   action/steering transport only when the original model supports
   it; historical timing-law fits are not formal neural proofs.

**Phase chart:** GROK0 empirical time-rescaling law **DONE in its
observed regime**; GROK1 translated Leech-vs-plain preliminary
benchmark **DONE**, mixed/negative geometry superiority; GROK2
nonzero-resonance, controlled same-architecture effects **OPEN**;
GROK3 transfer/learning-stage neuron steering **OPEN**;
GROK4 actual Leech-LILA language-model geometry and
TinyStories BPC original-claim replication **OPEN**;
GROK5 original-model formal neural/Agda weld **OPEN**.

The original bounded native GPU LILA dense smoke **IS COMPLETE**:
200 updates, genuine step-100 process restart, 8 hashed checkpoints,
900.6/955.1 target tokens/s, peak allocated 526.7 MiB, final SHA256
`d3c720651c33cda32efda788e0fbd504c14aff5b5e9b62870148de0ad11b5a80`.
It neither tests geometry-on (recorded `lambda_geo=0`) nor
independent heldout generalisation and therefore does not alone
establish a grokking transition.


## 11 November formal-first correction: LILA efficiency and complete AdamW / Sophontic / BIDI

**The objective is not merely improved terminal accuracy.** The
original LILA claim includes *faster time-to-generalisation,
fewer active neurons/parameters or lower effective dimension,
less training/inference compute, better compression and
quality at a given resource budget*. Terminal 100% modular
test accuracy of both controls does not settle that claim.
Actual `DASHIg` Leech/plain time-to-`t50,t95` ordering
is mixed across the existing two weight-decay cases;
keep the first experiments as **completed**, then
separately run the unpaid geometric penalty and
same-architecture ablations. Define and compare
`T_q` to each predeclared heldout threshold,
right-censored failures, realised active units,
FLOPs, wall time, memory, energy if available,
model/wire bits, BPC and task-relative quality.

**Formalise the whole learner BEFORE introducing new
implementation branches.** The exact new formal-first
master ledger is
`chboishabba/dashi_agda/Docs/LILAWholeSystemLearningEfficiencySophonticAdamWFormalMaxCut20261111.md`
on Agda PR #1442. Its L00–L08, S00–S04,
E00–E01, T00–T02, H00–H01, O00–O02,
F00–F01 obligation names are future
source-bound lemma targets, NOT freshly proved
declarations. Source-owner contracts verified
in existing modules include:
`GrokkingOperatorContract`, `GrokkingCOLBridge`,
`Mod97WeightDecayReceipt`,
`DASHIgGrokkingEmpiricalBridgeExact`,
`FullLearningStateFutureQuotientExact`,
`GrokkingCircuitTemporalAlignmentExact`,
`GrokkingInvariantSubspaceSelectionExact`;
PR #1094's `SemanticInterventionEquivarianceExact`,
PR #1095's `LilaGeometricRegularizerExact` and
`LilaWeylGrokkingFibreMaxCutExact`, and
PR #1265's `LILAForwardOnlyDustAdapterExact`.

**Crucial AdamW distinction:** the learning state is
`(weights, first/second moment, optimizer step,
parameter groups, RNG, data cursor/provenance,
geometry, history, intervention policy)`. Matching
current weights does NOT guarantee matching
future learning; this is already an exact Agda
counterexample and independently supported by
our actual 100→200 optimizer/RNG checkpoint resume.
The mathematical AdamW recurrence has a reference
specification, but the exact PyTorch/HIP update
refinement, `mdlMonotone`, real regularisation
codelength identification and source-bound
training trajectory are UNPAID. AdamW's
stepwise loss/MDL is not universally monotone.

**Sophontic-style LLM-driven neuron steering:**
use the existing paired semantic-intervention
protocol, distinguishing label-changing from
nuisance-invariant and structural interventions.
The actual LILA hidden tensor layer, target
concept, proposed steering action, decoding
consumer, heldout paired-correctness and
necessity/sufficiency must be jointly pinned.
LLM proposer agreement or output flip rate
is not paired correctness or causal mechanism.
The E8/369/trialectic/pants system adds genuine
potential structure for source-specific action,
independent face and boundary gluing, but neither
geometry/cardinality correspondence nor a
pants seam automatically supplies the source
neural model's intertwiner or modifies topology.

**New phase sequencing:**
P0 already-completed mod97 grokking, Leech/plain
prelim and 200-step native dense GPU restart;
P1 **whole-system formal specification/lemma
payment** (this tranche); P2 original geometric
speed/sparsity/TinyStories replication;
P3 Sophontic paired neuron steering;
P4 expanded grokking/AdamW/Dust comparisons;
P5 actual neural E8→369/pants same-object
weld; P6 original consumer/federated/C2
specialisation; P7 kernel-verified,
independently measured release.
All original-LILA, Sophontic, Dust,
DASHI and Schaka source authorship remains distinct.
**No new Agda kernel result, trained-model
improvement or GPU experiment is claimed** by
this roadmap update.


## 26 November — constructive signed action and original-claim steelman recut (CURRENT)

Controlling [M0–M8 roadmap and stopping rule](X369_GROKKING_GEOMETRIC_SOPHONTIC_DIALECTIC_TRIALECTIC_MAXCUT_20261116.md) updated at da35f3796f849c731c412328b36446d63693d08c; [source geometry §§22–27](X369_LILA_STABILIZER_CODEC_20261125.md). User instruction: implement and mathematically resolve every outcome determined by formalism/existing source/weights; ask for training only when a genuinely unknown learned outcome remains. No deterministic training handoff.

The declared finite signed task now has original-equation exact-real state-width12/hidden15, conditional exact FP hidden12, exact-real typed label guarantee through a finite horizon of 2^2390 steps, and a minimal 729-class typed future quotient retaining reversible seed/parity mark for physical integer values. Whole common-root parity-gate hidden12 excluded, unrestricted exact-real hidden12 equality still open. Typed consumer now attached to actual opt-in forward, explicit constructive checkpoint mode/source fingerprints, original affine head remains separately diagnosable. Local CPU reconstructed active-source equations pass 26244 labelled edges per mode/dtype, not a native/full-import/optimizer/physical cost receipt. No SGD, no release. This is a supplied-action constructive positive control, not proof of original language-model geometry superiority.

The strongest original steelman is that source-justified geometric constraints can remove known degrees of freedom, leaving an independently evaluated unknown residual for learning and potentially reducing data/time/active-compute/bit cost at the same heldout quality. Shared orthogonal Q/K rotation alone is a gauge; prior lambda_geo=0 smoke did not test regularization. A correct synthetic task is not TinyStories BPC or source semantic generalization. Keep the original reported claims, matched baseline and existing preliminary negatives intact. First recover original source tokenizer/checkpoint, real source-disjoint parser/export evidence, existing 40 native audit receipts and original frozen F3-B/F4 inputs; don't repeat known runs or infer missing receipts. Geometry/consumer/precision/codec formal checks and native physical measurement are separate from learned outcomes. If existing evidence does not settle a declared learning consumer, use the minimal matched same-function C2 bypass/coherent residual/capacity-matched null comparison on genuinely unknown structure, with hard supplied-action and wrong-character controls explicitly separate. Quantify time-to-quality, active compute/parameters, memory/bytes/throughput and heldout action/causal transfer. Original grammar feedback/auxiliary-only discrimination, independent semantic intervention N1–N5, BPC replication and release lockbox remain distinct; no geometric-sign moral claim. Full L7/96-arm sweeps deferred until a residual-relevant discriminator warrants them. No new run requested now.


## 26 November — current bounded residual cut

Controlling [M0–M8 roadmap](X369_GROKKING_GEOMETRIC_SOPHONTIC_DIALECTIC_TRIALECTIC_MAXCUT_20261116.md) and [constructive geometry §§30–31](X369_LILA_STABILIZER_CODEC_20261125.md) now record sharp cap feasibility, signed 14-scalar cap-energy profile with exact BIDI image, and attained uniform admissibility guard. This is a consumer-specific observer, not learned-state compression; actual fitted future closure, native numeric guard, independent semantic/causal evidence and same-consumer efficiency remain. Reuse existing formal/production owners. No known-action training, no native/Agda acceptance claim. Original source and historical evidence untouched.


## 26 November — M4 cap-profile obstruction

See controlling M0–M8 roadmap and constructive geometry §32: cap-profile universal future descent refuted by two source-legal exact counterexamples; actual fitted reachable-domain remains unresolved, with affine sphere-fibre criterion and existing consumer-repair owner. No training or full native acceptance.


## 26 November — exact affine future residual realization

See controlling M0–M8 roadmap and constructive geometry §33. Existing canonical future observable pullback specialized to X369 signed linear/cap quadratic forms, exact source-legal restricted rank4 energy and rank8 signed examples; actual fitted guards and nonlinear/source authority remain. No training, full native acceptance or original model changes.


## 26 November — staged nonlinear source weld

See controlling M0–M8 roadmap and constructive geometry §34: exact GELU forcing and branch cap interpolation through existing affine pullback compiler; full96 source-shaped assembly and symbolic branch acceptance, conditional on actual guard/coefficients. Fitted/guard/native/causal source evidence remains open. No training or original model changes.


## 26 November — controlled guard geometry

See controlling M0–M8 roadmap and constructive geometry §35. Exact frame/stabilizer tie-set receipt and selected Reynolds matrix transport; universal cap-profile plus raw mark affine linear refinement needs rank84 additional directions, not a lower bound for downstream nonlinear/fitted consumer. Current guard representation is not future closure. No training, native or original model mutation.


## 26 November — relative route and orientation guards

See controlling M0–M8 roadmap and constructive geometry §36. Exact top-2 relative logit and first-nonzero-triad zero-score fallback, independent source-legal separators, conditional frame-gauge elimination under simultaneous input/control action. Actual fitted next-guard closure and native acceptance remain open. No training or original source changes.


## 26 November — composed controlled source and delayed guard closure

See controlling M0–M8 roadmap and constructive geometry §37. Exact composed guarded reference, same-control shortest depth-two separator, existing finite refinement 1->3->4 on four-state closed fixture. Actual fitted authority, all-control/readout closure and native acceptance remain open. No training or original model changes.


## 26 November — actual source-bound future acceptance

See controlling M0–M8 roadmap and constructive geometry §38. Existing native checkpoint admission now offers opt-in actual consumer future graph/refinement and budget-safe negative witness. Local adapter checks pass; original new-architecture fitted bytes and gfx803 runtime unavailable here, so fitted/native result open. No training or migration.


## 26 November — executable finite future quotient receipt

See controlling M0–M8 roadmap and constructive geometry §39. Existing future refiner now emits optional executable quotient/section with exact source-edge, reachability and minimality verifier; saved separating words independently replayable. Local exact adapter acceptance only. Frozen original new-source checkpoint/native gfx803 replay remains required, no training or migration.


## 26 November — exact decoder-family and source acceptance repair

See controlling M0–M8 roadmap and constructive geometry §40. Original signed seed Hom rank6/nullity90; existing solver retains entire train-only affine family and diagnoses exact held-out compatibility without choosing on held-out observations. Existing future CLI registration-before-parse bug repaired and locally checked. Actual fitted/native/learned-generator evidence remains open, no training or migration.


## 26 November — signed common-Hom and maximum-cut reconciliation

See controlling M0–M8 roadmap and constructive geometry §41. Exact largest relation quotient and signed-sector maximal intertwiner rank, BIDI/partial inverse, actual native adapter to existing independent joint fit; local exact algebra verified. All remaining source-specific gates mapped to existing constructors. Actual original fitted checkpoint, native numerical/causal/trajectory/cost receipts remain distinct from deterministic algebra. No training or migration.


## 26 November — simultaneous original source/action/consumer finite weld

See controlling M0–M8 roadmap and constructive geometry §42. Exact seed/edge semantic compatibility, fixed-complement signed-defect admission, actual raw readout and joint future realization on the same original graph; independent semantic seed/edge replay. Local exact acceptance only; original checkpoint and native/fitted results, approximate real calibration, causal and physical evidence remain open. No training or migration.


## 26 November — M5 controlled-source conditional numerical refinement

See controlling M0–M8 roadmap and constructive geometry §43. Complete original ideal-real interval step including correlated frame/guard, exact GELU enclosure, continuous cap crossing, Reynolds and raw readout, with conditional explicit backend stage and affine error hypotheses. Local exact and high-precision regression acceptance only; original fitted gfx803 calibration and replay remain open. No training or migration.


## 26 November — M5–M8 controlled-source acceptance integration

See controlling M0–M8 roadmap and constructive geometry §44. Existing native admission now exposes explicit interval hypotheses, controlled-source factorial interventions, compatible frozen-chart cross_time comparison and matched terminal-consumer resources. Local helper acceptance only. Actual original checkpoint, native calibrated/numerical/causal/cost results, independent external consumer and authentic optimizer clock remain distinct obligations. No training or migration.


## 26 November — original evidence inventory and bounded source admission

See controlling M0–M8 roadmap and constructive geometry §45. Complete tracked-tree/release inventory did not locate authentic new-source fitted checkpoint; independent bounded audit stages and partial receipt integrity hardened, local helper tests only. Original native checkpoint/empirical evidence remains required; no replacement training or migration.

## 14 December — current native deliverables handoff

 [Current delivery cut](X369_TERNARY_SOURCE_ATTACHMENT_P0_20261213.md#current-delivery-cut--14-december-2026-controlling) controls the next packed ternary run (T0–T6), not original LILA claim replication. Current exact host acceptance 26/26; display-active integration open, no physical new chart run. Original claim, historic float checkpoints, matched original >=900 tok/s floor, scientific quality and release remain independent. Reuse collective original-factor transport as proposed incremental block acquisition; no new proof of general complexity or model quality.
