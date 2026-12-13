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
