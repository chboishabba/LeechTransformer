# Native LILA functional run — operator runbook

This run is a bounded, directly learned ternary baseline. It is not the historical floating-point migration, final autonomous hyperfabric, or a GPU admission. Original Leech-LILA: Anatolii Kornienko, DOI 10.5281/zenodo.18784424. The DASHI extension uses the original task and corpus boundaries.

Parent: [X369 implementation roadmap](X369_TERNARY_SOURCE_ATTACHMENT_P0_20261213.md).

## Run A: host-only acceptance, then actual corpus

1. Check out the registered dashiCORE #8 and LeechTransformer #5 source revisions. Preserve the existing project venv, native offline dependency policy and local corpus approvals. Do not use a GPU, CI or an alternative queue owner.
2. In the dashiCORE checkout, use [the native host gate](https://github.com/chboishabba/dashiCORE/blob/research/x369-packed-ternary-source-20261213/scripts/check_x369_forward_run_gate.py) with its CPU-only option and a new output directory. It must actually compile Rust, execute the native regressions and independent references, and return PASS_NATIVE_CPU_ONLY. Record the resulting receipt SHA-256 and exact source head. This status does not admit any GPU command.
3. Reuse [the admitted local token windows](../scripts/x369_local_token_windows.py). Their provenance JSON binds the reviewed source manifest, tokenizer, original train/development/heldout array identities, known lineage and window split. No new tokenizer or private-source traversal is performed by this runner.
4. Use [the native corpus runner](../scripts/x369_native_corpus_run.py) to prepare a fresh local directory. It preserves split membership, deterministically partitions windows into contiguous reset episodes and reports exact cross-split micro-window overlap. The input token address is represented by a composite ternary radix code. Radix proximity is not asserted to be semantic similarity.
5. Train with the same prepared identity and source/preflight hashes. Each invocation is bounded to 90 seconds. Every accepted training window publishes an exclusive checkpoint containing the complete compatible coefficient-loss relation. Interrupted runs retain their reported completed checkpoints; inspect any unreported checkpoint before choosing it. A checkpoint is not an optimizer tensor or an external learned magnitude.
6. Resume using an explicitly selected checkpoint and its SHA-256 in a fresh invocation directory. Resume does not replay historical training traces. The original independent family remains available; shared constituent candidates require separately checked equivalence constraints and are never irreversible evidence deletion.
7. Evaluate the same predeclared development split at earlier and later checkpoints. Use the heldout split only for independently registered evaluation, never for model selection. Generate with prompt token IDs only. The model feeds its own output into its next step; invalid codewords stop generation, with the emitted prefix retained. Decode externally using the same authenticated tokenizer if desired.

### Command interface (from the respective project directories)

Host acceptance in dashiCORE:

```sh
python scripts/check_x369_forward_run_gate.py --cpu-only --output /path/to/new/host-acceptance
```

Prepare in LeechTransformer:

```sh
python scripts/x369_native_corpus_run.py prepare --windows /path/to/admitted-windows --provenance-sha256 PROVENANCE_SHA256 --episode-steps 2 --output /path/to/new/prepared
```

The train, evaluate and generate subcommands share the following required flags: --core (dashiCORE checkout), --core-head (exact commit), --preflight (accepted host directory), --preflight-sha256 (receipt hash), --prepared (prepared corpus directory), --prepared-sha256 (manifest hash), and --output (fresh invocation directory). Resource limits --cells, --work and --scope are explicit logical solver budgets. Train accepts --max-new, optionally --checkpoint and --checkpoint-sha256. Evaluate requires the checkpoint/hash and --split. Generate requires the checkpoint/hash and --prompt followed by original token IDs, and accepts --steps. The runner records the actual status and checkpoint hashes; no implicit retry or GPU fallback.

## What constitutes success

- Native build and functional differential pass (including byte-identical resumed/uninterrupted credit checkpoint).
- Actual admitted training windows processed with matching native forward loss and retained coefficient objective.
- Continued learning without hidden float parameters, optimizer magnitudes, supplied latent states or expert IDs.
- Evaluation on independent data: exact token hits, invalid codes, trit-coordinate mismatch loss, constant training-majority baseline, elapsed time.
- Generation from prompt only, with refusal recorded rather than selecting an unadmitted token.
- Measured retention rows, solver work and elapsed time are distinct. No extrapolation to GPU throughput.

The initial radix-local-v1 architecture uses one expert, a learned constant nonempty route, per-coordinate F/T and readout bases, reset micro-windows and per-trit Hamming objective. It is intentionally a limited first language-data carrier, not a full learned semantic codebook, arbitrary cross-site connectome, token-level calibrated probability model or demonstrated language ability. Current source has no actual corpus run result. A poor-quality or refused result is a real outcome; use development evidence for obstruction-directed refinement, not heldout tuning.

## Run B/C: separate, held physical execution

The existing [supervised resident diagnostic](../scripts/x369_resident_supervised_acceptance.py) requires full host/shader acceptance and the original gfx803 admission, exact PCI identity, passive observer and resource-lifetime protections. CPU-only success cannot substitute for that gate.

Dynamic learned router/readout on the resident GPU and actual autoregressive device generation are still unpaid. The existing eight-binding selected-port adapter is source-written, not physical acceptance. The original ≥900 tok/s comparison is a measured performance target after functional execution, not a fabricated receipt or a reason to bypass device admission. No physical GPU run is requested by this document.

## Operator host acceptance — 13 December 2026

Operator reports full host preflight PASS_HOST_PREFLIGHT_ONLY on exact dashiCORE [423d9bf1](https://github.com/chboishabba/dashiCORE/commit/423d9bf14c8d74ef8cdeac198ade618ff977604d). All 14 stages passed: 52 Rust tests (0 failed, 41 filtered, reported test time 0.89s), release build, native sign-zero, conditional/junction/constituent/BIDI/reconciliation/persistent reference tests, native corpus functional differential, learned dispatch packet and host packet admission, shader build and SPIR-V validation. Receipt retained by operator at /var/tmp/dashiCORE_host_acceptance_423d9bf1/receipt.json. This is an operator-reported result, not an independently fetched receipt; no digest inferred. GPU executed=false, device created=false, no lease modification. Earlier source-written-only host status is superseded for this exact revision. Actual corpus quality, physical parity and dynamic resident routing/readout remain open.

Two next lanes may proceed independently: (A) actual admitted local corpus via the existing runner above using the full host receipt; (B) bounded supervised resident selected-port diagnostic, conditional on the existing headless, passive observer, PCI and lease gates. Use the exact tested core checkout, not a later untested code revision. From the Leech checkout containing the supervised runner, inspect existing lease status without recovery or override. Then use [the supervised runner](../scripts/x369_resident_supervised_acceptance.py) with --core, --core-head, --preflight, --preflight-sha256 (actual local receipt digest), --gfx803-observer-root (existing pinned observer checkout), --gfx803-observer-head, --output (fresh path). Do not proceed around a refusal. Physical diagnostic measures selected output/history parity and observed lifetime only, not fully resident task generation, driver-wide retirement or language quality. Preserve original 900 tok/s target for later actual task measurement.

## 13 December — real corpus result and next quality gate

Committed operator [host receipts](https://github.com/chboishabba/dashiCORE/tree/e6dd8f294714d0f47f561561503c2825c5aebc4d/docs/receipts/x369_host_acceptance_423d9bf1_20261213) and [corpus receipts](https://github.com/chboishabba/LeechTransformer/tree/5b37bdf3270e7f41ddae2ee608d2413a1ff63b64/docs/receipts/x369_native_corpus_423d9bf1_20261213) retrieved and inspected. Host 14/14 PASS; actual train 16 then resume +240 PASS; dev 67/16128 then 66/16128 exact, trit loss 63473 -> 61645; full-train majority baseline 893/16128; heldout 55/16128, baseline878, trit loss61956. Generation eight tokens, repeated pattern, no invalid readout; timing is eight-step CPU micro-measurement, not sustained GPU throughput or demonstrated language ability. Prepared 2048 vocabulary, 131072 train windows/258048 transitions; dev and heldout 8192 windows/16128 transitions each. Full-train exact micro-window overlap dev5790/8192, heldout5838/8192; document lineage isolation does not establish disjoint token windows. No evidence of actual data leakage solely from overlap. Report matched training-prefix coverage and unseen contexts; dev only for refinement, heldout result already reported, register independent future final evaluation. Operator reports physical diagnostic refused unresolved supervisor fault, no GPU commands, lease untouched. Preserve refusal and existing independent recovery owner; no override.

Actual carrier defect: single constant nonzero route r, per-digit F=a+b*r*x and T=c*r*h+d*F with readout e+f*h'. Since r^2=1, h'=c*h+r*d*a+d*b*x. At reset y=(e+f*r*d*a)+f*d*b*x, and later coordinates still depend only on their own digit history. Training cannot discover cross-digit relationships in this carrier. Independent Python exhaustive 13122 first-step and 13122 second-step comparisons passed; Lean source 757aa049 mirrors exact algebra, kernel unrun. Hamming digit objective is not whole-token loss; coordinate modes may synthesize a never-observed codeword.

New source: exact codebook indexed by original token address and packed codeword (2d42d7df, no semantic change, index memory overhead unmeasured). [Matched-prefix native audit](https://github.com/chboishabba/dashiCORE/commit/75fab0de91242f62be8506e084fd8e070e8b014c) compares native, same-prefix majority, bigram mode and two-token-context mode with suffix fallback. Bounded contextual readout repair candidate fits exact-token modes only on original checkpoint's training prefix, requires >=2 observations and strict improvement over native hits in that context; unresolved/unseen context retains original output. Counts are evidence metadata, emitted addresses identify existing trit codewords. It is a diagnostic candidate, not a deployed persistent recurrent repair or semantic transfer certificate. Evaluate overall, unseen exact windows and unseen contexts; no evaluation label selects a mode. Independent Python 1000 randomized repair controls/51628 observations confirmed nondecreasing training hit count; no generalization guarantee. New native CLI functional regression c4a341d3 source-written, not compiled here. [Leech admitted audit adapter](https://github.com/chboishabba/LeechTransformer/commit/12cc8fab5838d4e3074012c46268b0356e6255f3) binds both original train and development stream hashes, checkpoint digest and new accepted core binary. Use existing prepare identity and 256-window checkpoint, no retraining required. Run audit subcommand with same shared flags as evaluate, checkpoint and checkpoint SHA; development fixed, no heldout selection. Rebuild/accept new core source with CPU-only gate in fresh directory first. Old accepted 423d9bf1 remains valid for its own supervised diagnostic only after original independent lease admission. Next quality gate: compare matched-prefix native and lexical repair/controls; improve held-in development exact-token accuracy before expanding budget, use actual cross-site/consumer-repair geometry for persistent model rather than blindly adding windows. Current results prove functional native acquisition, not language quality. No new physical or native execution in this round.

## 13 December — cumulative campaign and dual-channel panel

### Preserve the accepted lexical baseline

The committed 423d9bf1 host and 256-window corpus receipts remain evidence for that exact revision only. The first model has 43 learned coefficients, seven address digits, one expert and two-transition reset windows. It is not equivalent to Anatolii Kornienko's original LeechGPT. The upstream [configuration](https://github.com/SPUTNIKAI/LeechTransformer/blob/main/config/config.py) and [model source](https://github.com/SPUTNIKAI/LeechTransformer/blob/main/models/model.py) define width 384, 12 layers, eight heads and feed-forward width 1536. The 20M-scale report is not a native equivalence or performance target already achieved. Original DOI 10.5281/zenodo.18784424.

### Timed baseline learning

Use [the cumulative campaign](../scripts/x369_native_corpus_campaign.py) with the original accepted core receipt, original prepared corpus, and the verified 256-window checkpoint. It calls the existing corpus runner, not another training engine. All common core/preflight/prepared/output/checkpoint and hash flags are unchanged. Default cumulative durations are 2, 5, 10 minutes; optional --minutes, --chunk-windows and --chunk-seconds. Each chunk is at most 90 seconds, adapts window count to observed progress, and requires a verified published checkpoint. A timeout can continue only with reported new checkpoints and no unreported checkpoints; any other failure stops. Development evaluation time is excluded; actual accumulated training invocation wall time and completed windows are reported. No holdout selection, no GPU activity. If the corpus is exhausted or a chunk fails, do not claim the requested duration was achieved.

From the Leech project directory and its existing venv, use:

```sh
python scripts/x369_native_corpus_campaign.py --core CORE_CHECKOUT --core-head CORE_HEAD --preflight HOST_DIR --preflight-sha256 HOST_HASH --prepared PREPARED_DIR --prepared-sha256 PREPARED_HASH --checkpoint CHECKPOINT --checkpoint-sha256 CHECKPOINT_HASH --output NEW_CAMPAIGN_DIR --minutes 2 5 10
```

### Independently supplied SLR/PNF input

[Parallel corpus preparation](../scripts/x369_parallel_corpus_prepare.py) reopens the existing [SLR support source](../scripts/x369_slr_signed_support_stage.py) and [native context readback](../scripts/x369_whole_source_indexed_transport.py); it does not introduce another semantic parser or use target tokens as SLR queries. The source is archived native replay, not a new independent current replay. A reviewed context-alignment JSONL is required. Its first object has schema x369.parallel-context-alignment.v1, the original prepared_sha256, source_owned_pre_target_alignment=true, alignment_provenance, and thirteen distinct ordered axis_names. The following objects are exactly in original train/development/heldout window and transition order; each supplies split, window (zero-based), step (zero-based), prefix_sha256 (SHA-256 of canonical JSON of the input tokens through the current token, with final newline), available_before_target=true, and context. Context is explicitly null for missing evidence or an object containing path (relative to context-root), sha256, capsule_digest, family, query, and thirteen distinct three-string bindings [pair_ref,direction,side] in axis order. Independent axis meaning and causal cutoff must be supplied by the governed source owner; hash and alignment checks do not prove temporal or semantic authority. No aligned TinyStories context manifest has been supplied or executed in this round.

Each axis becomes five trits: signed support, presence, positive support, negative support, authentication. The original source references remain in the hashed alignment. Missing, neither and both do not collapse to the same complete input. Authentication does not equal truth. The default 384-wide panel is a declared bounded chart, not 12-layer LeechGPT; seven initial history sites are consumed at readout for a 2048-token vocabulary, other sites remain addressable/free. Only seven initial signed axes enter that default demanded cone. Explicit residuals and other axes are retained in the input but broader learned wiring is still open. The existing one-expert constant-route restriction and per-trit objective remain.

```sh
python scripts/x369_parallel_corpus_prepare.py --prepared PREPARED_DIR --prepared-sha256 PREPARED_HASH --alignment CONTEXT_ALIGNMENT_JSONL --alignment-sha256 ALIGNMENT_HASH --context-root NATIVE_CONTEXT_DIR --width 384 --output NEW_PARALLEL_DIR
```

Use --ablate for a separate explicitly missing-evidence comparator with the same alignment, architecture, token stream and split membership. The result has a distinct checkpoint identity. The current source requires the new native host functional gate to pass with parallel_corpus_functional=true; do not pass off the earlier 423d9bf1 receipt as acceptance of this source. Then use the existing train/evaluate commands or cumulative campaign with the new prepared directory and identity. No migration of old radix-local-v1 coefficients is inferred. Parallel generation is deliberately refused until causal source-context supply for each predicted token is attached; no silent lexical-only substitution. Dynamic resident GPU routing, actual model checkpoint attachment, and physical GPU readmission remain separate; do not bypass the existing lease.

Testing status: independent exact support and consumer-cone checks executed; native 66-wide resume/intervention and 384-wide one-step acquisition/two-step cone regressions source-written. New Rust, Python integration against actual SLR data, formal kernels and physical device execution unrun. No CI. This is engineering traceability and risk control, not external ISO or NIST compliance certification.
