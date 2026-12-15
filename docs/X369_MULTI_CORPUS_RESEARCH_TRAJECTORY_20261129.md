# X369 multi-corpus research trajectory: local source gate
29 November 2026. Companion to DASHI X369WholeProgrammeClosureLedger20261129.
Original Leech-LILA: Anatolii Kornienko. DASHI extension; retain all upstream
authorities separately. Do not alter original R1, R4, F5 or active mod3 registration.

## Coarse source first, then consumer-relative refinement
The shared carrier retains exact source bytes by address, source family,
revision, lineage, split, explicit history edges and independent evidence.
No learned label replaces a prover or SLR Rust authority. Existing
x369_whole_source_indexed_transport.py remains the original SLR specialization;
run_x369_r1_native_source_only.py remains the original native R1 gate.
The new corpus gate is adjacent, not a replacement or a proof of truth.
Formal counterpart: X369ResearchCorpusConsumerWeldExact (DASHI #1550),
specializes the existing joint consumer theorem and uses master OODA kinds.

## Local preflight (no training, no upload)
Create a private local root of reviewed exports, with opaque IDs and no secrets.
Manifest schema x369.corpus.v1, assets list. Each asset requires:
id, family (agda/lean/gpt/slr/gwb/lila/algebra/experiment), revision,
lineage, group, split (train/development/heldout), relative path, sha256,
parents (list of asset IDs), reviewed (true). A group is a known leakage
component, e.g. cross-prover theorem family or related conversations.
Parent links are actual historical ancestry only, not arbitrary imports.
All known revisions/duplicate/group/parent components stay in one split.
Use separate corpus registrations for leave-family-out and chronological
evaluations; if the heldout is a later revision of a training theorem, it
is a within-lineage forecasting study, NOT independent generalisation.
Unknown near duplicates and provenance require a separate review; the
gate does not discover them. Exact original proof bytes are not transformed.
Keep manifest and trajectory files local; even opaque hashes/IDs may be
sensitive. GPT exports must be reviewed/redacted locally before admission,
preserve branch/parent identity, distinguish user and assistant messages,
and never claim an assistant assertion is verified. Do not scan an entire
chat directory, follow arbitrary links, or ingest reserved F5.

    python -m scripts.x369_corpus_admission --root ROOT --manifest MANIFEST --manifest-sha256 SHA --output NEW_INVENTORY

For explicit research links use x369.research-links.v1, manifest_sha256,
edges list. Each edge has id,before,after,goal,action,consumer,residual,
kind (think/look/test/act), outcome (refined/closed_for_consumer/
physically_executed/unresolved/rejected), evidence (list of asset IDs).
Use opaque local references for goal/action/consumer/residual. Before
must be a declared direct parent of after. Evidence refs are same split.
A closure label remains declared_unverified even if evidence is attached.

    python -m scripts.x369_research_trajectory --root ROOT --manifest MANIFEST --manifest-sha256 SHA --links LINKS --links-sha256 SHA --output NEW_TRAJECTORY
    python -m unittest -v tests.test_x369_corpus_admission tests.test_x369_research_trajectory

## Remaining exact source and learning welds
C0 actual source exporters: Git immutable blob/commit and theorem/goal
coordinates from Agda/Lean, local reviewed dialogue branch exporter,
original SLR native producer (unchanged), original LILA/experiment receipts.
Current manifest is explicit admission, not automatic source discovery.
C1 correspondence: independently checked theorem/goal identity, actual
kernel proof-state/action/outcome replay with exact toolchain/import
closure; no cross-prover equality by matching theorem names.
C2 trajectory: align dialogue turns to actual source commits and kernel
receipts; retain contradictory and unresolved alternatives. Reuse OODA,
residual salience, Stage13, pants and independent trialectic face owners.
C3 corpus leakage: review known components, near-duplicate and cross-source
lineage, chronology, independently frozen heldout and F5 separation.
C4 trainable view: exact tokenizer/span and reversible source residual;
independent family-specific action/observation adapters. Apply existing
joint future theorem: equal chart implies equal outputs and equal next
chart for every permitted input; counterexample retains distinguishing
residual. No inferred universal semantic identity.
C5 preregister matched geometry on/off, formal feedback on/off and semantic
feedback on/off (factorial where budget permits), matched capacity,
initial function, data order and optimizer; compare single-family and
joint corpora, independent cross-family heldout, proof repair validity,
action utility, time/active compute/bytes to quality. Use original
dynamic null and native interventions; do not train known deterministic
group actions. Establish small discriminators before broad sweeps.
C6 actual native gfx803 evaluation, independent formal/semantic verifier
receipts, explicit unknown/no-result states and consumer-relative release.
Existing mod3 campaign remains unchanged; no new training registration
until source adapters, split and comparison contracts are ready.
No current native corpus files, GPT logs or fitted checkpoints accessible
to author; new suites and kernels not executed in author environment.

## Git source acquisition extension
scripts/x369_git_corpus_acquire.py (340fa32) and test bfaa8ee
read only explicitly selected literal local commit blobs with Git replace
objects disabled; the dirty worktree is irrelevant. Selection schema
x369.git-corpus-selection.v1, assets list with the same manifest fields
except git_path replaces path. The reviewed blob SHA256 must be supplied
independently. One repository per invocation; use separate fresh private
directories, then review combined manifests for cross-repo leakage.
The adapter emits content-addressed bytes and the standard inventory.
It does not enumerate repositories or extract theorem/goal coordinates.
It buffers selected blobs, so select a bounded batch of files, not whole
large archives; each Git command has a 90s timeout, not a global timeout.

    python -m scripts.x369_git_corpus_acquire --repo REPO --selection SELECTION --selection-sha256 SHA --output NEW_PRIVATE_ROOT
    python -m unittest -v tests.test_x369_git_corpus_acquire

C0 is now partly implemented for pinned Git sources; actual selected
Agda/Lean objects, historical trace extraction, local reviewed dialogue
export, cross-source lineage and kernel/source replay remain open.
The actual committed test is unrun.


## C0–C4 continuation: actual local dialogue, corpus union and formal source
New source-written adapters (tests committed, not executed):
- x369_chat_corpus_acquire.py 6bdb252 / 56c8cec, tests 3acf8b0 / 7b48b45.
- x369_corpus_union.py dd3ae88, test 482ac16.
- x369_formal_source_spans.py 92d90d2, tests 079b7ef.
- x369_formal_replay.py 2559ce4, test a48abe6.

Chat acquisition takes the standard conversations.json array (not arbitrary
chat-log formats), exact export hash and explicit reviewed selection
x369.chat-selection.v1. Each conversation contains conversation_id, lineage,
group, split, messages [{node,id,sha256,reviewed:true}], optional
excluded_ancestors {node:canonical_node_sha256} for reviewed system,
developer or tool ancestors only. Per-message hash is SHA256 of UTF-8
JSON of {"role":role,"parts":parts}, sorted keys, ensure_ascii=False,
separators comma/colon with no spaces. Only reviewed user/assistant text
parts are copied; unselected user/assistant ancestors, unsupported parts,
unknown parents and changed bytes refuse. Alternate branches remain
distinct, structural and explicitly excluded ancestors are recorded by
node hash in private-source-map.json. This is a selected text projection,
not a lossless copy of export metadata, and not automatic redaction.
The source map binds the original export hash. Keep source map and all
assets private. A real export may contain unsupported structures; refuse
rather than fabricate a parent. Current implementation reads the input
JSON in memory; bounded preselected exports are advisable.

    python -m scripts.x369_chat_corpus_acquire --export EXPORT --selection SELECTION --selection-sha256 SHA --output NEW_PRIVATE_ROOT

Union stage reopens each private batch under a common local ROOT, then
rechecks the combined manifest using the original admission owner.
x369.corpus-union.v1 has batches [{manifest:relative_path,sha256}].
It detects exact byte, declared group/lineage and ID collisions across
Agda/Lean/GPT/other batches. Each constituent has to be parent-closed.
The merged manifest paths are relative to ROOT, NOT the output folder.
No automatic theorem-family or near-duplicate detection; unknown
cross-source links remain debt, not a passed independence gate.
Admission reads explicitly selected heldout bytes to check identity;
do not include reserved original F5, and do not treat this as a blind
evaluation lockbox. No trainer receives heldout text here.

    python -m scripts.x369_corpus_union --root ROOT --spec UNION --spec-sha256 SHA --output NEW_PRIVATE_UNION

Formal span binder x369.formal-spans.v1 has manifest_sha256 and spans
[{id,asset,start,end,span_sha256,theorem_ref,goal_ref,evidence:[asset IDs]}].
Half-open UTF-8 byte offsets; split codepoint refused. Preserve prefix and
suffix as source residuals, reopen their concatenation with the span,
bind evidence to same split and original source byte identity.
Theorem and goal names are declared coordinates, not parser or kernel
results. Cross-prover correspondence still requires independent typed
maps and actual proof objects, never name equality.

    python -m scripts.x369_formal_source_spans --root ROOT --manifest UNION_MANIFEST --manifest-sha256 SHA --spec SPANS --spec-sha256 SHA --output NEW_SPAN_RECEIPT

Local prover process runner takes a trusted operator-supplied compiler,
source, exact clean local worktree revision and binary/source SHA256.
Use an isolated worktree, trusted project and locally installed real
compiler; args explicitly chosen by operator, NEVER sourced from corpus.
Repeated --compiler-arg=ARG passes chosen arguments, followed by source.
90s maximum direct subprocess timeout; not a sandbox or process-tree
resource supervisor. It captures stdout/stderr and process result,
rechecks source/worktree and compiler bytes. A zero exit is not theorem
acceptance; toolchain/import closure, ignored caches, options, axioms/sorry
audit and exact proof-state trace must be independently resolved. The
test uses a fake executable deliberately to verify nonpromotion.

    python -m scripts.x369_formal_replay --repo CLEAN_REPO --revision FULL_SHA --source RELATIVE_LEAN_OR_AGDA --source-sha256 SHA --compiler ABSOLUTE_COMPILER --compiler-sha256 SHA --seconds 90 --output NEW_PRIVATE_RECEIPT
    python -m unittest -v tests.test_x369_chat_corpus_acquire tests.test_x369_corpus_union tests.test_x369_formal_source_spans tests.test_x369_formal_replay

Use the original x369_research_trajectory after union admission to bind
actual history edges and evidence assets. C0 explicit Git/dialogue
acquisition and C3 declared cross-batch isolation now written; C1
source byte span/process replay written, independent proof-state and
import closure not yet; C2 actual dialogue-to-commit correspondence
remains operator/source evidence; C4 exact source token/transition
interpretation remains. No training or F5 access, no change to active
GPU registration or historical 67-module regression manifest.


## Scope correction — corpus is not world or reasoning representation

User clarification: Agda/Lean files, local GPT conversation text, and SLR
exports are ordinary optional training corpora alongside or instead of
TinyStories. Do NOT require world ingestion, OODA trajectory alignment,
Stage13/pants/SLR interpretation, formal semantic annotation or cross-prover
correspondence before ordinary token training. Previous corpus admission
and source/trajectory adapters are optional provenance/diagnostic tools,
not universal prerequisites. The original TinyStories/R1/R4 replication
and active mod3 registration remain unchanged and separately labelled.

Immediate experimental path:
1. Reuse the existing tokenizer/fixed-window next-token training path
   (Leech #5 scripts/train_lila_dense_gpu_smoke.py and its native token
   validator) where compatible. Add ordinary text input/packing only
   where necessary, with pinned corpus/tokenizer/sampling seeds, local
   reviewed GPT text and independent train/dev/test manifests. Compare
   single corpora and mixtures at matched token budget, model, objective,
   data order and compute where applicable. No new semantic ontology.
2. Construct a separate formal completion benchmark from independently
   checked source files: hide a seeded span, proof body, lemma use, or
   theorem body while retaining the permitted context; store the original
   target privately. Prefix/suffix infilling requires an explicit prompt
   serialization or objective; do not pass the target in the model input.
   Use exact-match and token loss as diagnostics, but accept an alternative
   proof if it checks the unchanged goal under a trusted original import
   environment and proof policy. Reject sorry/admit, unapproved axioms,
   changed statement or evaluation harness. Existing source span and
   prover replay are useful but not sufficient for theorem acceptance.
3. Distinguish random masks/within-family splits (completion/interpolation)
   from held-out file, theorem family, repo or chronology (generalization).
   Freeze test tasks before model selection; do not train on their solutions
   or equivalent copies when making independent generalization claims.
   Randomize masking within split; use seeded matched tasks across arms.
4. Measure ordinary held-out CE/BPC, formal completion success and
   kernel-checked proof success, sample/compute efficiency and existing
   geometric/crystallisation observables. Only subsequently investigate
   learned representations, optional structured feedback and interaction
   with the world (SLR/LES/provers). The world, corpus, and evaluation
   environment have independent contracts.

This supersedes any earlier language requiring C1–C4 semantic/trajectory
completion before baseline training. Existing corpus tools remain useful
but optional. New masking benchmark and actual corpus packer are not
implemented by this documentation change; no execution or training claimed.


## 29 November — ordinary corpus and warm checkpoint maximum cut (CURRENT)

Restore original six-phase hypothesis (exploration, harmonic discovery,
partial crystallization, phase coordination, geometric closure,
consumer-sensitive cleanup) and the separate original P0–P7, R1–R5,
M0–M8 and N1–N5 endpoints. The corpus is ordinary text, not a world
or an OODA prerequisite. Warm historical ordered learner and dense
language model are different architectures; no implicit transplant.

Reopened existing prepare_real_leech_tokens.py (local-text line documents,
original SentencePiece tokenizer), lila_dense_training_parity.py (strict
loader/consecutive token validation), train_lila_dense_gpu_smoke.py
(ordinary next-token objective, seeded cursor and resume), historical
restore/seed_weld/exact_seed_split, phase_reverse_solve, actual native
learning phase and geometry training owners. Reuse, don't duplicate
their original campaigns. Existing 40 snapshot reports and previous
warm/fresh public composition summaries remain evidence; new audits
read actual checkpoint bytes on operator host, not fabricated.

### Implemented source and runbook (new independent diagnostics)

1. scripts/x369_local_token_windows.py (116f1a9/bf10e49) consumes a
   simple reviewed local corpus manifest, uses actual pinned SentencePiece
   tokenizer bytes, partitions into nonoverlapping consecutive windows
   within each document, removes duplicate windows and cross-split exact
   token collisions before seeded sampling. Outputs train/development/
   heldout_ids.npy, compatible with existing dense trainer. No world
   annotation, proof parsing or trajectory linkage required. GPT can
   use reviewed JSON text projections or --gpt-format plain-text. A
   private manifest is the explicit source list; unknown near-duplicates,
   tokenizer information loss (unknown tokens reported), family mixture
   quotas and blind lockbox remain separate. This is a bounded in-memory
   pilot packer, not large-scale streaming. Keep private data local.
   Exclude reserved original F5 entirely. Independent heldout arrays
   are not model input during training.

       python -m scripts.x369_local_token_windows --root ROOT --manifest MANIFEST --manifest-sha256 SHA --tokenizer MODEL --tokenizer-sha256 SHA --output NEW_DIR --length 128 --train-rows 1024 --development-rows 128 --heldout-rows 256 --seed 41

   Existing train_lila_dense_gpu_smoke consumes only train_ids.npy; its
   original smoke semantics and registration unchanged. A new pilot
   needs separate settings, source checkpoint/config hashes and output
   directory. No automatic training or fresh model comparator yet.

2. scripts/x369_formal_completion.py (d308af5) uses a pinned source
   selection x369.mask-selections.v1 with manifest_sha256 and selections
   [{id,asset,start,end,span_sha256,mode,chars}]. Half-open UTF-8 byte
   span; proof-body uses explicit selected span with chars=null;
   random-span uses seeded contiguous Unicode codepoints within span.
   Prompt retains prefix/suffix, private reference retains exact target
   and reconstructs original source bytes. Exact-match and candidate
   materialization helper; no candidate code executed. Repeated reference
   in visible context is flagged privately, not automatically excluded.
   Keep PRIVATE-reference.json off trainer/model input, use split-
   appropriate prompts only, and freeze heldout tasks before selection.
   A reference may itself be unverified. Exact match does not imply
   theorem validity; alternative proof requires actual independent
   prover-owned unchanged-statement/import/axiom audit in isolated
   environment. Do not run arbitrary generated Lean/Agda code on host.
   No infill objective or completion generation driver implemented yet.

       python -m scripts.x369_formal_completion --root ROOT --manifest MANIFEST --manifest-sha256 SHA --spec MASKS --spec-sha256 SHA --seed 41 --output NEW_PRIVATE_TASKS

3. scripts/x369_warm_seed_intervention.py (993741d/4ebb37d) uses original
   authenticated paired historical restore (positive step only), fixed
   canonical six-coordinate A and exact rational Reynolds split B=E+R.
   Measures original seed, reconstructed B, E, R, E+norm-matched random
   complementary projection under same frozen historical recurrence,
   readout, public train/composition probes. Report realized FP32 norm
   and reopening errors rather than assuming ideal arithmetic. Null
   is complement/norm matched only, not a full phase/gauge or optimizer
   control. No parameters changed, no optimizer step or training claim.

       python -m scripts.x369_warm_seed_intervention --checkpoint PT --sha256 SHA --source-head HEAD --phase-manifest MANIFEST --phase-manifest-sha256 SHA --phase-receipt STEP_JSON --phase-receipt-sha256 SHA --output NEW_RECEIPT --contexts 2 --batch-size 32 --null-seed 719

   Run each positive snapshot separately with existing gfx803 wrapper
   and external 90s hard watchdog/checkpoint scheduling if needed;
   this diagnostic does not enforce a whole-process deadline. Step0
   requires separate original phase-restore authority, not silently
   admitted. Use existing x369_phase_reverse_solve on historical
   manifest/audit snapshots for signed phase, common Hom, six faces and
   prior intervention diagnostics.

4. scripts/x369_warm_seed_time.py (3c2ad0f) joins same-manifest,
   same-arm, same-canonical-chart receipt sequence. Selection schema
   x369.warm-seed-time-selection.v1 with expected_steps (ordered unique
   positive step ints) and receipts [{path,sha256}]. Recomputes exact
   B=E+R, orthogonality, energies and delta decomposition. Missing
   snapshots retained, no interpolated onset. No phase classifier.

       python -m scripts.x369_warm_seed_time --selection SELECTION --selection-sha256 SHA --output NEW_TIME_RECEIPT

5. scripts/x369_dense_corpus_eval.py (a9a61db) strict original dense
   checkpoint loader, genuine native next-token CE and top1 on fixed
   hash-pinned windows, independent fixed layer output probes (sample
   Gram effective rank, coordinate triad DC/real/imag/power/zero). Only
   small diagnostic eigensolve on CPU, all inference native gfx803.
   Coordinate triads are not task Fourier characters, no routing on
   dense model, no BPC without byte coverage. Actual E8/Leech/language
   MoE and independent semantic action observers remain to weld.

       python -m scripts.x369_dense_corpus_eval --checkpoint PT --checkpoint-sha256 SHA --config CFG --config-sha256 SHA --ids DEV_OR_HELDOUT_NPY --ids-sha256 SHA --output NEW_EVAL

   Use development for learning curves; final heldout only for frozen
   evaluation, never select on it. Both config flags optional together
   when checkpoint includes authentic config.

Five new regression modules (test_x369_local_token_windows,
test_x369_formal_completion, test_x369_warm_seed_intervention,
test_x369_warm_seed_time, test_x369_dense_corpus_eval) source-written,
not executed. Existing 67-module registration and mod3 owners unchanged.
No original F5 access, private data or actual binary checkpoint reads
in authoring environment. No new formal kernel result.

### Remaining coupled scientific endpoints

- Recover actual 40 historical snapshots and all prior audit receipts,
  run cross-time split and frozen interventions on predeclared probes;
  reconcile actual source fingerprint/runtime if old artifacts disagree.
  Step0 separate restore, actual learned nonlinear recurrence/guard
  and E8/Leech source action alignment remain.
- Reverse-solve warm mechanism: compare full warm vs E-only/R-only
  vs E+matched null and phase-scrambled controls with identical starting
  recurrence/function where feasible, report initialization differences
  otherwise. Frozen inference effect is not a learning-speed result.
  Actual parameter transplantation, optimizer reset/continued-state
  distinction, matched training and independent transfer remain open.
- Ordinary corpus packer and dense evaluator ready as source; build
  fresh matched geometry-on/off language training adapter with original
  model, same data/tokenizer/order/budget/optimizer; preserve true native
  resume. Existing synthetic mod3 six-arm/three-seed campaign unchanged.
- Formal task generator written; actual accepted source selections,
  infill task encoding/decoding, generated candidate evaluation with
  isolated independent prover, unchanged goal/import/axioms/no-holes
  policy, theorem-family/near-duplicate split and new lockbox remain.
- Complete original LILA R1–R5 and N1–N5, P3/F2/F3 learned recognition,
  P6 independent C3^2 comparison, M4 fitted future quotient/refinement,
  M5 native numerical bounds, M8 same-consumer resource comparison.
  Preserve original TinyStories replication, prior negative results and
  source authority separately. No new semantic annotations required
  for baseline corpus training. World/SLR/LES are distinct experiments.
- W5 actual Monster/Leech/Suzuki/FLM and W6 continuous physical geometry
  remain independent P0 lanes in DASHI ledger. W7 source/kernel and
  empirical verification distinct from source-written constructions.


## CURRENT continuation — historical reverse-engineering to trainable seed interventions

Reference owners reopened: X369_EXACT_OPERATOR_TRANSPORT_MAXCUT_20261127,
x369_exact_operator_transport.Historical, x369_phase_reverse_solve,
x369_translate_paired_checkpoint.restore/seed_weld, exact_seed_split,
audit_x369_frozen_history_intervention (actual rerouting vs fixed selected
IDs/weights and norm/displacement-matched nuisance), FairResidualLinear
and native snapshot/trace owners. The previous exact stored-value
h=S(z+e)+r construction and cap/guard/consumer separator debt are retained.
The historical operator receipt is bounded, not a closed future quotient.
The prior translated geometric warm arm discarded the original seed;
this new pilot is complementary: it keeps the original paired
historical architecture and changes only the actual seed parameters.

Direct readback of committed x369_native_translation_readout_direct_20261127.json:
all 288 branch coordinate pairs of each A,B,E,R satisfy mean-even
and signed-odd parity (1152/1152 string-rational equality checks).
For a historical six-row basis, B_{i,e,+}=B_{i,e,-} for i<3,
B_{i,e,+}=-B_{i,e,-} for i>=3. Inverse is the plus branch in each
expert block, transposed to the actual mean_seed and residual_seed
first three columns. Remaining three residual columns stay untouched.
This is a real parameter-image weld, not an inference-only history edit.
Native FP32 basis reopening/cast defect is recorded separately.

New scripts/x369_historical_seed_training.py c0e18f4, 792921f, 42005f2,
4ccf73c implements five arms, same original historical architecture:
fresh (random base and trainable init, same donor frame), full warm,
E-only, R-only, E+norm-matched parameter-image complementary null.
Null is generated in paired parity image then projected by prior exact
Reynolds owner, no arbitrary history vector or unmarked action supplied.
All warm component arms retain non-seed donor parameters and unused
seed columns. Reject nonrepresentable basis; compare actual forward
and fixed probe after installation. Same donor frame verified on
fresh and resume, reset AdamW all arms, same seeded minibatch draws,
fixed horizon; original checkpoint untouched. Full recurrent trace
probe on public training rows binds resumable model/optimizer/RNG,
and scores train/public composition at each chunk. This is continued
learning on the SAME synthetic task, not novel-task transfer. Fresh
vs warm compares all donor knowledge and prior compute is unequal;
E/R/null comparisons isolate initial seed differences conditional on
the donor recurrence. Norm matching is ideal-real; cast defects recorded,
not a phase-scrambling or full optimizer gauge control. No F5.

New scripts/run_x369_historical_seed_pilot.py e6ab093 and tests
test_x369_historical_seed_training/test_x369_historical_seed_pilot.
Fixed 5 arms x 3 seeds 41/42/43, 2000 steps, 100-step chunks, no
composition-based decisions; lowest authenticated completed step
selected, one child per chunk with <=90s hard timeout. If timeout
before publication, preserve partial artifacts and explicitly inspect
orphans; reduce chunk size only in a NEW registration. Do not alter
existing mod3 registration or overwrite original donor outputs.

    python -m unittest -v tests.test_x369_historical_seed_training tests.test_x369_historical_seed_pilot

    python -m scripts.run_x369_historical_seed_pilot --checkpoint HISTORICAL_PT --sha256 DONOR_SHA --phase-manifest HISTORICAL_MANIFEST --phase-manifest-sha256 MANIFEST_SHA --phase-receipt HISTORICAL_STEP_JSON --phase-receipt-sha256 STEP_JSON_SHA --source-head HEAD --output NEW_PILOT_DIR --steps 2000 --chunk-steps 100 --chunks 15 --hard-timeout 90

Use same authorized gfx803 wrapper and original pinned donor (see earlier
27 Nov runbook); actual local input files and receipt SHA must be used,
not guessed. New registration includes source head. No user run
requested yet; continue implementation through cross-time/causal
evaluation and actual independent unknown-task/corpus transfer welds.

Remaining: full historical 40 snapshot audit and step0 restore;
matched relative-phase / norm-displacement controls on learned
recurrence and readout rather than seed only; joint state/consumer
geometry and inactive expert/cap guards; optimizer continuation
as its own experiment; actual fresh/matched language model training,
formal completion decoder and isolated independent verifier. Reuse
prior native mod3 frozen intervention for causal routing, never substitute
synthetic nine-point task phases for arbitrary language phases.
The two new regressions are source-written, unrun; actual native donor,
full package imports and GPU outcomes not available here. No formal
kernel result.


## CURRENT continuation — recurrent operator / readout phase and completion weld

Reopened historical exact transport and original phase_audit, seed pilot,
FairResidualLinear, cross-triad basis, effective_dense and independent
label_permutations. Prior negative fixed global C3 and gauge-confounded
fixed-null results remain binding. Do not infer learned action merely
from a coordinate projection.

New x369_affine_phase_components.py c8599c5/db973b8:
For each effective affine matrix W, take explicit order-three input and
output permutations p,q (coordinate triads for historical expert and
transition matrices; original class-permutation table for readout rows).
G acts by simultaneous index permutation. Exact rational stored-value
P=(I+G+G^2)/3; E=PW, R=(I-P)W. G is an orthogonal permutation so P
is self-adjoint and idempotent. The relative-input-phase control
N=R with input index cyclically permuted commutes with G, hence PN=0,
||N||=||R|| and <E,N>=0. E+N therefore preserves total weight energy
and E; reports displacement and degeneracy. Bias projection uses only
output permutation; relative-phase control keeps original bias. No
claim of independently learned chart, full signed S3 action, nonlinear
conjugacy or true relative phase across all layers. Exact rational
calculations on stored values, explicit native cast error. The null is
energy matched, not displacement/rank/gauge matched in all senses.
Router, orientation, caps, nonlinearities and seed remain unchanged.

New x369_affine_phase_intervention.py c7150f1 restores authentic
original checkpoint, folds effective native weights using existing
owner, requires full recurrent trace-probe parity BEFORE editing,
and compares original/edited histories, logits, route IDs, signs and
weights at actual steps on fixed public train/composition probes.
Scopes experts/transitions/readout/joint, arms full/equivariant/
residual/relative_phase. Optional original phase_audit refits edited
chart independently; bounded public diagnostics not release.

    python -m scripts.x369_affine_phase_intervention --checkpoint PT --sha256 SHA --source-head HEAD --phase-manifest MANIFEST --phase-manifest-sha256 SHA --phase-receipt STEP_JSON --phase-receipt-sha256 SHA --scope transitions --arm relative_phase --output NEW_RECEIPT --phase

New trainable affine adapter retains FairResidualLinear frame and
coefficients, shifts original frozen dense base to target minus
native delta, measures actual effective install defect; readout/bias
use actual parameter edits. Same architecture but changed initial
function; not exact continuation of optimizer. No arbitrary history
edit silently translated into parameters. Historical training owner
528c314 and separate pilot scheduler 862053c now support --scope
seed/experts/transitions/readout/joint. Seed default unchanged in
meaning; affine arms fresh/warm/equivariant/residual/relative_phase.
Separate registration/output per scope; prior unexecuted pilot
registration schema gains scope, no migration of existing registrations.
Use existing documented pilot command adding --scope and NEW output.
Do not launch all 75 trajectories automatically: frozen causal results
and preregistered scientific question should guide a separately fixed
pilot, never heldout results or original F5. All matched arms reset
AdamW, donor frame retained. Prior compute unequal; same-task further
learning, not independent cross-task transfer.

New x369_historical_pilot_phase.py 236ec57 reopens exact pilot
checkpoint, pinned donor, pilot manifest and step receipt; checks
runtime, source head, donor frame and full recurrent probe before
calling original phase_audit. One checkpoint per invocation; native
post-training, no optimizer step, no imposed phase sequence.
Keep all pinned source files/head identical from pilot to audits.

    python -m scripts.x369_historical_pilot_phase --checkpoint DONOR --sha256 SHA --source-head HEAD --phase-manifest HISTORICAL_MANIFEST --phase-manifest-sha256 SHA --phase-receipt HISTORICAL_STEP_JSON --phase-receipt-sha256 SHA --pilot-manifest ARM_MANIFEST --pilot-manifest-sha256 SHA --pilot-receipt ARM_STEP_JSON --pilot-receipt-sha256 SHA --pilot-checkpoint ARM_PT --output NEW_PHASE_RECEIPT

New x369_formal_causal_completion.py 0808261 and
x369_formal_completion_score.py 7747276: actual native dense model,
original tokenizer, immutable public prompts only, one explicitly
selected development/heldout task, deterministic greedy causal prefix
continuation, max token budget and explicit prefix truncation. No
private reference read, no suffix input, no trained FIM claim. Preserve
generated IDs, decode text and report unknown tokens. Separate scoring
reopens private reference and candidate hashes, reconstructs exact
candidate file, measures exact match only; never executes generated code
or asserts theorem acceptance. These files are local private artifacts.

    python -m scripts.x369_formal_causal_completion --prompts PROMPTS --prompts-sha256 SHA --checkpoint PT --checkpoint-sha256 SHA --tokenizer MODEL --tokenizer-sha256 SHA --split development --task-id ID --max-tokens 32 --output NEW_COMPLETION

    python -m scripts.x369_formal_completion_score --prompts PROMPTS --prompts-sha256 SHA --reference PRIVATE_REFERENCE --reference-sha256 SHA --completion COMPLETION --completion-sha256 SHA --output NEW_PRIVATE_SCORE

Config/hash optional together for decoder if checkpoint has config.
Formal task selection and reference known-good acceptance still
operator/prover-owned. Alternative proof credit needs isolated
trusted theorem checker with unchanged statement, permitted axioms,
import closure and no holes. Existing original-source process replay
is not that verifier and must not execute arbitrary generated source.

New five regression modules:
test_x369_affine_phase_components, test_x369_affine_phase_intervention,
test_x369_historical_pilot_phase, test_x369_formal_causal_completion,
test_x369_formal_completion_score; expanded historical pilot tests.
Source-written, not executed. No local donor binaries, native GPU
results, proof acceptance or independent holdout data available.
Existing registered mod3 and original historical phase owners unchanged.
Continue before operator handoff: independent prover verifier,
matched language fresh/warm/geometry controls with existing trainer,
true FIM if desired, actual router/relative phase/retained consumer
welds, unseen-task transfer and time-indexed causal summary. W5/W6
remain independent. No new mathematical or physical source acceptance.


## CURRENT continuation — matched dense corpus learning, restricted verifier and phase joins

Reopened original dense train/resume owner (train_lila_dense_gpu_smoke),
strict teacher loader, original LeechConfig/LeechGPT, dense capacity
negative control, earlier phase reverse-solve, cross_time and actual
completion scorer. No replacement training objective or world ingestion.
Prior exact historical transport and original release restrictions remain.

### Matched ordinary language learning
x369_matched_dense_corpus.py b912f92/6a0045d and
run_x369_matched_dense_corpus.py a022015 implement a new independent
fixed 4-arm x 3-seed pilot: fresh_off, fresh_on, warm_off, warm_on;
seeds 41/42/43. Same original dense architecture and fixed source buffers,
same state within each fresh/warm on/off pair, original token windows
and absolute-step seeded sampler, AdamW reset and original gradient
clipping, original native checkpoint/reload/optimizer/RNG owner.
The only on/off intervention is lambda_geo (default .01 vs 0).
This tests the geometry LOSS, NOT C2/C3/E8 architecture vs matched
nongeometric architecture. The warm prior training budget is unequal.
No heldout input to training; original F5 excluded. Default 200
steps/25-step chunks, <=90s hard subprocess deadline. Keep a NEW
registration and same source head throughout. The scheduler checks
paired initial state hashes and capacity, immutable scope and contiguous
checkpoint hashes. If deadline or orphan, preserve and inspect; do
not delete receipts to manufacture resume. Bounded pilot, not release.

    python -m scripts.run_x369_matched_dense_corpus --teacher PT --teacher-sha256 SHA --train-ids TRAIN_NPY --train-ids-sha256 SHA --source-head HEAD --output NEW_PILOT --steps 200 --chunk-steps 25 --chunks 12 --hard-timeout 90

Optional config and config-sha256 together. Separate corpus registrations
for TinyStories, formal and reviewed GPT etc. Compare matched token
budgets, do not conflate training objective with CE. For each selected
checkpoint use existing x369_dense_corpus_eval on independent DEV_NPY,
using embedded checkpoint config (do not override lambda_geo with donor
config). Keep actual test/heldout frozen until final independent evaluation.
New x369_matched_dense_summary.py 4384adc joins training and dev receipts
using exact checkpoint and data identity, recomputes seeded row order,
matches token budget and initial state, compares CE, incremental training
time and layer probes, keeps missing steps explicit. Selection schema
x369.matched-dense-summary-selection.v1:
{dev_ids_sha256,expected_steps,training_rows,records:[{training,
training_sha256,evaluation,evaluation_sha256,checkpoint_sha256}],schema}.
No causal conclusion, automatic phase classification or release.

    python -m scripts.x369_matched_dense_summary --selection SELECTION --selection-sha256 SHA --output NEW_SUMMARY

### Restricted independently checked Lean tasks
x369_restricted_lean_check.py 8864b6e supports a deliberately small
tactic alphabet (rfl/ring/ring_nf/omega/norm_num/simp/decide/trivial/
assumption, optional leading "by "). Other generated answers return
unsupported_candidate, not theorem failure. It does NOT execute the
arbitrary generated candidate source. Operator must supply a trusted,
reviewed standalone goal template tied to the exact public task hash,
including permitted imports and unchanged target statement, ending
with two spaces + __X369_TACTIC__ + newline in the named
theorem x369_checked_goal ... := by. The checker appends #print axioms
x369_checked_goal and rejects extra/unrecognized output, nonzero exit,
stderr or axioms outside the permitted list (sorryAx never allowed).
Policy schema x369.reviewed-lean-goal.v1:
{schema,task_sha256,reviewed_standalone_goal:true,template_sha256,
allowed_axioms:[...]}. Statement mapping is reviewed, not inferred
from a token mask. Environment schema x369.lean-mount-closure.v1:
{schema,lean:absolute_path,lean_sha256,lean_path:[absolute_paths],
mounts:[{path:absolute_canonical_directory,tree_sha256}]}.
Tree hash computed by tree_hash over sorted relative paths, contents,
modes and symlink targets; reject symlink outside selected closure.
Mount only trusted toolchain/library roots, not home/private corpus;
dependency closure including runtime loader/libs must actually be
available. Use pinned bubblewrap binary, isolated namespace, no host
root bind or fallback, cleared environment, read-only mounts and
temporary workspace. Trusted imports/template and local mount stability
remain operator assumptions. Do not infer automated theorem identity
from policy hash. Actual Lean/bwrap/toolchain environment untested here;
may fail closed on local namespace/toolchain restrictions. Timeout
bounds compiler subprocess, not the mount hashing pre/postflight.

    python -m scripts.x369_restricted_lean_check --prompts PROMPTS --prompts-sha256 SHA --completion COMPLETION --completion-sha256 SHA --policy POLICY --policy-sha256 SHA --template TEMPLATE --template-sha256 SHA --environment ENV --environment-sha256 SHA --bwrap BWRAP --bwrap-sha256 SHA --output NEW_CHECK

A positive is restricted reviewed standalone goal checked, not original
source-file acceptance or general alternative-proof verification.
No arbitrary Agda term or Lean proof generation executed. Remaining:
prover-owned automated theorem mapping, general safe proof-term interface,
Agda checker, independently selected known-good source tasks, full
trusted environment and actual native checker receipts. The narrow
pilot can already measure supported tactic completion once run.

### Joined historical learning trajectories
x369_historical_pilot_trajectory.py 43ae3b5 reuses original cross_time
(train-fitted chart transport, heldout-public composition diagnostic)
and reverse_solve.summarize (task-gauge defect, anchored phase,
common Hom, cube, intervention). Binds phase audit to original training
receipt and checkpoint hash; fixed arm, seed, source, probe scope;
missing times explicit; rank-deficient chart remains refused. No
interpolation or imposed six-phase sequence.
Selection schema x369.historical-pilot-trajectory-selection.v1:
{schema,expected_steps,pairs:[{audit,audit_sha256,receipt,receipt_sha256}]}.

    python -m scripts.x369_historical_pilot_trajectory --selection SELECTION --selection-sha256 SHA --output NEW_TRAJECTORY

Five new test modules source-written, unrun. No native checkpoint
binaries, private corpus, Lean mount environment or actual GPU
available here. Old registration/model owners not changed. Remaining
critical path: complete actual matched geometry ARCHITECTURE comparisons,
route-specific causal and dynamic-nuisance alignment, novel task transfer,
general proof verification/Agda and independent frozen evaluation.
W5/W6 source-specific mathematical/physical endpoints remain independent.
Continue implementation; no operator execution handoff yet.


## CURRENT continuation — ordinary-corpus R4 route architecture and causal controls

Reopened original R4 zero-score transplant owner
models/x369_fair_c3_residual.py, original R4 native-SLR runner,
screen_bounded_c2_vs_c2c3_router_fresh, original F3 causal and
mixed-orientation ensemble, HistoryOrbitMoE.select_source_experts,
c3_matched_router_control and previous frozen mod3 intervention.
The existing R4 source action is the architecture comparison owner;
ordinary corpora do not need original R1 SLR export or semantic labels.
Original R1/R4/F3/F5 remain independent and unchanged.

New x369_ordinary_r4.py 52bf6f6/8faf77f/cc078a1:
strict guarded independent-history C2 donor, original zero-residual
transplant, one full model at a time on native gfx803; bitwise original
vs clone logits, normalized hidden and recurrent history parity on
fixed training window before any training. Freeze all inherited
parameters, same 2*d trainable residual scores per layer. Three arms
C2 capacity control, coherent C3 and sample-dependent q-gated mixed
C3. No replacement expert or architecture; route prior comparison
only, not entire C2 vs E8/Leech architecture or C3^2 acceptance.
Measure dynamic-null mask diversity on actual initial training inputs;
fail closed if no variation observed. Original source model immutable.
Train ordinary next-token CE with frozen dropout/eval mode, reset
AdamW, weight_decay=0, same deterministic absolute-step row draws.
Only residual delta/optimizer/trace stored and reloaded, no full donor
copy in checkpoint. Verify frozen source digest and recurrent replay,
exact row cursor and contiguous checkpoint chain. Development CE,
per-row losses, route occupancy, training time and peak allocation.
Exact train/dev token window disjointness only; unknown lineage and
historical donor corpus independence are not certified by this runner.

New run_x369_ordinary_r4.py b4d2fe8: separate immutable registration,
3 arms x 3 seeds (41/42/43), default 200 steps/10-step chunks, <=90s
hard subprocess timeout, one child GPU at a time, equal initial
probe/base/capacity/runtime signatures. No development-based scheduling
or best-checkpoint selection. Use new output dir; preserve orphan if
timeout. Source hash and config fixed; do not change prior registrations.

    python -m scripts.run_x369_ordinary_r4 --teacher C2_DONOR --teacher-sha256 SHA --train-ids TRAIN --train-ids-sha256 SHA --dev-ids DEV --dev-ids-sha256 SHA --source-head HEAD --output NEW_PILOT --steps 200 --chunk-steps 10 --chunks 9 --hard-timeout 90

Config and config-sha256 optional together. Use reviewed ordinary corpus
and tokenizer-compatible train/dev windows from previous packer. No
reserved F5 or final holdout supplied. The repaired C2 donor is not
the dense TinyStories teacher; different source architectures have
different acceptance contracts.

New x369_ordinary_r4_summary.py 929cf98 reopens registration and
checkpoint hashes, checks contiguous chunk trace and deterministic
sampling, reports matched token budgets, per-seed/step C2/coherent/
mixed paired CE (including row-level contrasts), costs and missing
steps. No development selection; per-row differences not independent
document-level statistics. Separate corpus registrations for TinyStories,
formal and GPT text.

    python -m scripts.x369_ordinary_r4_summary --root PILOT --registration-sha256 SHA --training-rows N --output NEW_SUMMARY

New x369_ordinary_r4_causal.py e0d8120 reopens exact delta, native
runtime, source manifest and same training-window recurrent probe.
One selected layer receives original route_probe_action: coherent
relative shift, mixed orientations, random matched displacement.
Local comparison evaluates actual source selector on IDENTICAL
baseline x,h, records route changes/weight L1 and realized activation
norm/displacement errors; returns original route, so local baseline
trajectory is not modified. Separate end-to-end runs apply the chosen
router-only action at selected layer, leave actual expert inputs and
history update rules untouched, measure CE/per-row CE and occupancy.
Subsequent histories may diverge; this is not a fixed-history
comparison over all time. 4..16 fixed null draws. F3 exact feature
metric does NOT automatically transfer to composite R4 features;
no semantic phase or learned action proof. Independent F3 source
ensembles and dynamic q-gate controls remain distinct owners.

    python -m scripts.x369_ordinary_r4_causal --manifest ARM_MANIFEST --manifest-sha256 SHA --receipt STEP_RECEIPT --receipt-sha256 SHA --delta DELTA --teacher C2_DONOR --teacher-sha256 SHA --train-ids TRAIN --train-ids-sha256 SHA --probe-ids DEV_OR_INDEPENDENT_PROBE --probe-ids-sha256 SHA --source-head HEAD --layer L --output NEW_AUDIT

Use development probe for diagnostic selection, never reserved F5;
actual blind evaluation requires separate frozen registration. Run
one bounded layer/draw scope externally; causal audit itself has no
whole-process watchdog. Record original donor and input hashes locally.

Four new regression modules source-written, unrun. Actual donor,
native GPU and corpus bytes not available. The original architecture
and active mod3 owners not modified. Remaining: full C3^2 and
E8/Leech capacity/initial-function matched language architecture,
fixed-ID/weight versus rerouting history controls in actual language
recurrence, exact composite R4 feature metric or counterexample,
independent natural task action and transfer, general Lean/Agda
checker, proof-known-good task selection, final independent lockbox.
Actual historical/ordinary pilot execution and complete empirical
phase/consumer/numerical closure remain; W5/W6 mathematical/physical
source paths independent. No execution handoff yet.


## CURRENT — proof-first composite R4 and selected-history closure

User instruction: continue construction until empirical evidence is
actually necessary; do not hand off execution for identities that
can be solved exactly. Reopened original F3/F4 metric,
projected router score weld, actual HistoryOrbitMoE source,
q_gated_mixed_c3_mask, R4 interval certificate and DASHI original
directed polynomial / conditional codec / LeechWeightedHistoryMoE
and X369R4SourceReceiptAndHistoryFibreMaxCut20261117 owners.
Prior signed-history routing collision and arbitrary future-fibre
criterion remain binding.

For each triad define q(x)=((a-b)^2+(b-c)^2+(c-a)^2)/2.
An arbitrary external +/- cyclic shift on every triad preserves
q, sum, product, and thus unary wave invariants. The complete q
vector stays the same, so the sample-dependent R4 gate (fixed base
mask xor q>mean(q)) stays unchanged in ideal arithmetic. External
and internal cyclic phase rotations commute. The inherited C2
feature displacement squared is A=2 sum q(abs(x_j)); the history
absolute block is unchanged. C2 residual duplicates this energy;
C3 coherent or q-gated residual contributes D_e=2 sum q(x_j)q(h_ej)
from original directed polynomial owner. Therefore composite
concatenated feature displacement squared is 2A for C2/C2 and
A+D_e for C2/C3 and C2/dynamic-mixed-C3, independent of each
external sign. This solves the ideal composite *unweighted feature*
metric for cyclic controls, not generic random nuisance, native
rounding, score or semantic action. Original F3 exact null was
not wrong; its composite extension now explicit.

New x369_r4_composite_exact.py 5a673f6 and regression b820a39:
exact rational q gate, absolute/directed feature energies, relative
score using original shared head and retained history DC terms,
existing interval selection/softmax owner. Common unary x terms
cancel in ideal relative score, but native shared offset rounding
must be independently bounded. Strict order certificate uses
externally supplied score-error intervals, not invented FP bounds.
Exact separating example: x=(1,0,0,1,0,0), h0=(1,0,0,0,0,0),
h1=(0,1,0,0,0,0), inherited head zero, coherent residual head reads
first directed self coordinate, biases zero. External coherent
(+,+) gives ideal scores (0,1); external mixed (-,+) gives (1,0).
Both feature energies are 6 per expert; opposite strict top1.
Hence metric equality cannot imply score/route equality.
Local independent SymPy replay: 10/10 symbolic identities
(directed energy for four external/internal turns, q and absolute
coordinate rotation); explicit score witness (0,1)/(1,0) checked.
Committed Python regressions not executed. DASHI formal bodies
X369CompositeR4FeatureMetricExact c2a929b/b62e9f1 and
LeechRoutePatchConsumerExact 6bbed61 kernel unrun.

New x369_language_fixed_route.py 7a20168 and test 4951fd8:
for identical edited x,h, source selected execution is expert-local.
At any expert, next memory is U_i if selected else h_i.
Two routes have equal next history iff U_i=h_i at every
symmetric-difference expert; common selected updates agree in
ideal arithmetic. Exact output delta = sum_i (w'_i-w_i)V_i with
zero-extended weights and identical local values. Thus same
selected set, different weights changes output but not ideal next
history; same current output can conceal a future history residual.
This refines prior exact consumer quotient, not a proof of
arbitrary-word congruence. Native adapter reopens original step via
execute_selected, gather/scatter of selected histories, then
compares frozen baseline, geometric and norm/displacement-matched
history intervention with original IDs/weights vs reroute. Checks
inactive retention and measures common update/patch/rounding
defects. Source-shaped arithmetic only; actual kernels may differ
with batch grouping. New optional --history in ordinary R4 causal
runner 2ac21c6. No baseline history mutations; returns baseline path.
726c839 attaches source composite feature/q-gate/centered-score
diagnostics. Native FP gate may change near equality, so measure it
rather than assert. Random control reports discrepancy to cyclic
formula; it is not certified to satisfy it.

Remaining proof-first cuts: actual source interval exporter and
strict pairwise/cap/orientation bounds; reuse X369R4SourceReceipt
and exact consumer-fibre owners. Actual fitted parameters/state
required to instantiate those bounds. C3^2/E8 architecture
same-function/equal-effective-capacity controls and independently
labelled unseen task transfer remain. General Lean/Agda proof
completion verifier still restricted, corpus is ordinary data,
not world. Historical/ordinary campaigns are source-written,
unrun; don't execute to rediscover above identities. Native
execution becomes necessary for authentic stored state, rounding,
causal learned effects and transfer/quality/cost. No original
training owner or registration change, no F5 access. W5/W6
independent unchanged. Continue source construction before handoff.


## CURRENT continuation — exact guards and effective route capacity

Reopened existing X369R4SharedScoreConsumerWeldExact,
X369R4SourceReceiptAndHistoryFibreMaxCut20261117, ConsumerFibreRepairExact,
original interval certificate, native HistoryOrbitMoE, F6 scorer,
certify_punctured_nine_exact and actual punctured/E8 feature owners.
No F5/F6 lockbox data or active registration touched.

1. x369_r4_guard_exact.py 6e4470f/922b78d: conditional rational guard
   enclosures from input/parameter intervals and independent native
   error intervals. For n triads q gate uses (n-1)q_j - sum_{k!=j} q_k,
   eliminating the repeated uncertain q_j. Errors supplied in scaled
   comparison units; equality belongs to non-flip, uncertainty refused.
   Fused relative score via abs(history) differences and directed
   activation coefficient against history difference, common ideal
   unary cancels. Strict membership/order and real selected-softmax
   intervals use original B2-B6 owner. Native softmax not certified.
   Odd orientation: strict sign, or exact zero with first-nonzero
   fallback, including fixed zero. Cap comparison: squared norm and
   original binary64 denominator floor; rounded ratio/cast and actual
   cap output remain separate. Not a universal ROCm roundoff theorem.
2. x369_route_capacity_exact.py e31e2c0/637670c:
   ideal expert-relative structural active column bounds at width d:
   C2 and C3 d of 2d; compact punctured-nine d of 3d/2; matched F6
   punctured-nine 4d/3 of 2d; E8 5d/8 of d. At d=384 this is
   384/384/384/512/240. The F6 tail is nonlinear on a compact prefix,
   not new spatial axes. For fixed nonzero Fourier activation pair
   (a,b), dot/wedge of history (c,d) have scaled inverse
   a*dot-b*wedge=(a²+b²)c, b*dot+a*wedge=(a²+b²)d.
   Compact relative directions are independent on unrestricted real
   histories with each activation pair nonzero, by the existing
   invertible puncture-wave chart. F6 tail functions on its relational
   coordinates can be independent of their linear coordinate:
   t=1,2 yields determinant log(3)-2log(2)=log(3/4) !=0.
   This supports the larger functional rank on unrestricted history,
   not actual learned rank. E8 only structural upper bound here.
   Exact finite stored feature design after subtracting expert 0,
   rational RREF pivot columns B and exact D=B*C reconstruction;
   transport original head by C*w. Equal finite design rank r=min
   of ranks selects r independent columns per arm; deliberately
   restricts higher-rank arms, not lossless transport for them.
   Bound exact matrix size; actual corpus states, rank conditioning,
   heldout rank and cost remain to measure. Source unary native
   discrepancies refuse. No inference of semantic action from rank.
3. x369_matched_route_residual.py 5de1e09/79767e2:
   new scoped zero-score residual adapter on original C2 source
   selector, with selected expert-relative columns from C2/C3,
   compact/matched C3² or E8 feature owners. Separate residual
   parameters, no changes to base router, expert, recurrent update,
   source class or active registrations. Same ideal initial function;
   byte-level full step parity required at zero on actual probes.
   Does not yet implement multi-layer matched campaign, optimizer
   checkpointing or independent design data selection. Finite
   rank parity is not equal compute or nonlinear recurrence proof.
4. x369_r4_stored_site.py 065884d/6076b18 and ordinary causal
   runner 2698fb2: optional --stored-sites 1..8, authentic ordinary
   checkpoint/row context, actual original step returned unchanged.
   Recomputed logits admitted only if selected IDs and weights
   reopen original route bytewise. Retain all exact stored rational
   x,h, weights, bias, gate masks, signs, ideal and observed relative
   scores, observed discrepancy and strict same-site decision.
   These point discrepancies are measured AFTER observing native
   scores; not independently certified predictive error intervals.
   Keep private source receipts local. No generalization or native
   precision bound implied by point replay.

Formal source X369PuncturedPairRouteConsumerExact 5cfd0f2 consumes
existing common unary score law and adds denominator-free dot/wedge
inverse and zero residual relative score proof. Kernel unrun.
Independent local SymPy 14/14: two inverse identities, zero residual,
eight q guard cancellations, two finite design identities and one
nonlinear tail determinant. Four new Python test modules committed
but unrun; no native source checkpoint, corpus, GPU or formal kernel
acceptance here.

Remaining proof-first frontier: independent FP arithmetic enclosures
for original source kernels (point replay is not that proof), actual
orientation/cap and full future observation/successor congruence
on fitted domain or separating residual; capacity-design capture from
training-only native states and matched multi-layer pilot using
new residual adapter; full C3²/E8/Leech source alignment and resource
comparison, unseen-task transfer, general Lean/Agda verifier and
known-good task selection. W5/W6 independent. Actual learned
rank/quality/causal behavior need native evidence; no user execution
handoff requested yet. Original F6 nominal-count comparison is
not replaced or reclassified as effective-capacity matched.

## CURRENT controlling disposition — usable network P0
See [P0 ready-to-use network](X369_P0_READY_TO_USE_20261129.md). U0–U4 native corpus, training, resume, dev perplexity and prompt inference are the critical path. Advanced geometry and general proof checking are subsequent; existing research gates are retained but no longer block initial use. New single-run driver and native generation written, unrun. Continue integrated readiness before additional research infrastructure.

## Controlling clarification — one LILA/DASHI geometric learner
User correction: the original dense LILA and the DASHI geometric extensions
are one continuing network programme, not a nongeometric baseline followed
by an unrelated advanced learner. Original author Anatolii Kornienko owns
Leech-LILA (DOI 10.5281/zenodo.18784424) and original geometric learning,
resonance, compression and grokking claims. DASHI contributes typed source
geometry, signed history, C2/C3/C3², E8/Leech correspondence, consumer
residuals and reverse-engineering/learning controls. Reopened README,
models/model.py, 11 Nov original-claim roadmap and
Leech369TrialecticWaveLearningArchitectureBidiExact. Same LeechGPT owner
already supports dense, guarded HistoryOrbitMoE and E8SharedOrbitHistoryMoE.
Dense and guarded/active expert paths are different executable configurations
of that family, not different research programmes. Dense is a source
reproduction/control, not the sole intended P0 network. Original common
orthogonal Q/K transform is an ideal attention gauge; QR placeholder is
not certified lattice automorphism. Original resonance and learned route
mechanisms are distinct; lambda_geo=0 is a control, not the intended default
by implication. Preserve authentic checkpoint settings and report actual
active branch, geometry, gate and objective. No silent dense fallback.
P0 U0-U4 must support the existing integrated geometric language configuration
as well as original dense control: strict source/config/tokenizer admission,
active guarded/student/deployed mode, explicit trainable parameters and loss,
checkpoint/optimizer/RNG resume, CE/perplexity and actual route/phase/resonance
observations, prompt inference through the SAME trained configuration.
Existing ordinary R4 delta owner and matched dense owner should be unified
through explicit dispatch, not incompatible weight loading. Current P0
CLI only dispatches dense owner: this is a real integration gap, not a
reason to defer geometric network to U5. U5 is comparative experiments and
additional effective-rank architecture controls, not first geometric use.
Historical arithmetic checkpoints remain separate task-specific donors;
no automatic transfer into language weights. Formal 24=3*(9-1), E8,
punctured-plane, C3 and semantic actions retain typed non-identification.
No new execution or kernel acceptance from this correction.


### CURRENT P0 active integrated learner
Leech #5 active source configuration now dispatches through original P0
CLI for preflight/train/resume/eval/generate/status and two-chunk smoke.
Reuses existing LeechGPT, HistoryOrbitMoE/E8SharedOrbitHistoryMoE,
original resonance loss, optimizer/RNG and checkpoint owner. Explicit
student or deployed active path (no zero-gate fallback), preserved
frozen gate/teacher/source parameters, sparse gradient coverage and
actual active MoE update verification, strict source config and corpus
identity, CE/PPL, route/history/phase/resonance observations, same-branch
generation. Original dense remains control, not sole P0 model. See
Leech docs/X369_P0_READY_TO_USE_20261129.md CURRENT section for actual
private active spec and smoke command. Source-level U0-U4 integration
written, regression/native execution unrun; local assets and GPU acceptance
remaining. Native uninterrupted parity, larger budget, resonator training
and horizon extension remain distinct; no quality promotion. Original
registered research campaigns unchanged; mathematical endpoints parallel.

### CURRENT P0: own learned DASHI/LILA network first
Prefer recovered repaired language C2 and authentic fitted C3 residual if available; original LILA reference/control optional, efficiency working hypothesis. Historical arithmetic grokking states not interchangeable with full GPT. New receipt-bound recovery, pretrain baseline, sustained advance and curves integrated into P0 runbook. Warm recovery distinct from exact optimizer/RNG continuation. Source written/unrun. Native smoke on actual own network next; no new theoretical or original-model gate. See X369_P0_READY_TO_USE_20261129.md CURRENT section.

### CURRENT native P0 operational milestone
Operator report at 0df360a: 8/8 P0, 329 source files, repaired R64 C2 warm recovery, actual gfx803 train/resume/eval/generate through step6. Dev CE 4.99033 -> 5.2017 -> 5.5316 -> 5.4453; initial quality degraded, no efficiency claim. Train 8.71–14.79 tok/s; generation 2.66 tok/s. Tiny 45/32 windows pilot. Preserve old pinned source/spec/run, use new external bounded sharded dev evaluator (653ca56) rather than mutate old run. Quality stability, corpus expansion and runtime reliability now P0; mathematics parallel. See controlling runbook for exact report boundaries, commands and unrun new utility.

### CURRENT P0 stable warm learning
New old-source-compatible warm branch planner (explicit parent, relative LR, new optimizer), new reviewed group split and existing corpus packer, sharded step0 and sparse cadence, synchronized KV/history cache probe. Preserve original 0df360a run and accepted receipts. Proposed parent0 rate .1 trial, then expanded ordinary corpus; no claimed improvement or new native acceptance. See controlling P0 runbook CURRENT section.

### CURRENT P0 native stable learning and cache acceptance
Operator 30 Nov: 3e-5 stable parent0 step10 dev CE 4.938933 vs 4.990333, PPL 139.621 vs 146.985, top1 215 vs 231 /2016. Two endpoints, no monotonicity or efficiency proof. Native synchronized cache same 16 IDs at step6/10, 9.14x/7.96x measured probe speedup, nonzero FP residual retained. 168 Agda files, 1024/64/128 windows, expanded native preflight PASS, training pending. New explicit cached/full generation modes and immutable cadence curves/row coverage committed, unrun. Continue actual expanded training, stable run, prompt usability, no original dense or math gate. See controlling runbook.

### CURRENT — coherent C3 integrated P0
See X369_C3_FORWARD_BLOCK_FEDERATION_P0_20261130.md. Actual accepted language checkpoint was C2, not fitted C3; inherited signed C2 + coherent C3 residual now explicit warm target. Forward-only exact-real head and final affine contractions, retained prefix signed probes, actual block-denoiser training, immutable prefix cache, same-card owner training and matched campaign source written. Independent contraction checks 18/18, C3 inverse 3/3, actual new regressions/native/kernel unrun. Existing AR remains accepted and immutable; further quality, hidden-credit, C3^2/E8, distributed durability and efficiency claims open.
