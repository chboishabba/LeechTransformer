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
