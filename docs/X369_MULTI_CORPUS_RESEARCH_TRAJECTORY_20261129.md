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
