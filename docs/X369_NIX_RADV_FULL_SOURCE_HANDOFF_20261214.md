# Nix RADV full-source execution and next gates

## December 14 — full-source native credit and generation (operator reported)

The [campaign receipt](receipts/x369_nix_radv_full_source_campaign_operator_20261214.json) records the exact previously accepted Vulkan/core/LILA stack, initial checkpoint generation, 511 new disjoint ranges, full cumulative table parity and post-campaign generation. No new reported kernel GPU faults; desktop active. The entire 131072-window train split was acquired (258048 cumulative transitions); 130816 new windows in 248.63 s, 1051.03 active and 1035.84 end-to-end transitions/s. This is a source-complete acceptance, NOT a full 5-minute duration or 10/30-minute qualification, and not a like-for-like original LILA 900-token/s contract. Native checkpoint credit_00131072.x369 hash 7e7f5550e5e7a3d3069dbe701683db45639d1a65415dc739c1b9bac6b29c2899. Both generation runs emitted six tokens then reached an invalid readout stop; post-campaign output/history parity passed. Six-token device rate is not sustained useful language throughput. Full-train exact 1139/258048 (0.4414%) is a quality result, not a parity failure; teacher-forced invalid=0 is distinct from autoregressive invalid stop. No physical retirement or release promotion. Raw workstation receipt files remain local.

### Execute next without repeating passed work

1. Preserve raw source/plan, checkpoint, observer, display, journal, and both generation outputs in durable storage. Do not run another credit256 or replay the exhausted corpus as disjoint training. No routine reboot.
2. Existing native corpus evaluator supports parallel-panel-v2-w384; evaluate both credit_00000256.x369 and credit_00131072.x369 on the SAME original development split with the same source identity and accepted native binary. Do not tune on heldout. Record exact, invalid, trit loss and constant-majority exact. This is CPU-only model evaluation, not CPU training fallback. Use the native runner evaluate command (not legacy lexical audit, which is not admitted for parallel checkpoints). Example below. Decode actual generated IDs with the original tokenizer, not a guessed vocabulary. The autoregressive failure is a model/readout obstruction; investigate via original codebook/whole-token guard and causal history, preserve the invalid stop until a constructive repair is validated. Existing block receiver is a separate bounded next capability test, not evidence that readout repair is solved.
3. Longer durations need genuine additional disjoint reviewed windows. Current campaign_scope requires same prepared hash, exact predecessor lineage, increasing prefix and actual completed predecessor duration. Current training_identity includes complete train manifest, so a larger file changes identity. Do not edit header/manifest/lease to bypass. Implement a checked append/prefix-preserving continuation against original token bytes, split/source lineage, cumulative table and checkpoint, with new identity and independent native replay, or qualify a new independently prepared corpus with a fresh campaign lineage. No old windows counted as new. At measured rate and similar window lengths, an isolated 10 min needs about 320k NEW windows and 30 min about 960k; sequential durations need cumulative capacity, not just a larger cap. Size only estimates, no acquisition claimed.
4. Existing per-range execution spawns native range-plan and merge-range, both reparse full source, plus resident construction/close per range. 127.76 ms summed fence latency vs 248.63 s active time indicates dominant time outside submit-to-fence, not a measured attribution to any single overhead. Profile these existing owners before optimizing; persistent native source/range verification and resident allocation reuse are concrete candidates. Keep full independent parity and original terminal checkpoint guard.
5. Schaka reviewed-wheel CPU build remains independent. Resolve/build/compose in locked gfx803-oci-build Nix shell. Qualify later through the current ordinary observed device gate with reviewed HIP runtime; preserve current LILA generation/credit evidence, do not run prior incident-bound one-shot or unpatched control. No publication until actual exact reviewed candidate qualified.

Example CPU evaluation, from the accepted LILA checkout (CORE, HOST, PREPARED are the actual successful packed-run paths; use the final accepted core host receipt, not old 92608cd5):
    
    for CP in "$CP256" "$CPFULL"; do
      "$RADV/bin/gfx803-radv-python" scripts/x369_native_corpus_run.py evaluate \
        --core "$CORE" --core-head 0a89656d52f440f2afa4b08d5dbfb1b5c013562e \
        --preflight "$HOST" --preflight-sha256 "$(sha256sum "$HOST/receipt.json" | cut -d ' ' -f1)" \
        --prepared "$PREPARED" --prepared-sha256 "$(sha256sum "$PREPARED/manifest.json" | cut -d ' ' -f1)" \
        --checkpoint "$CP" --checkpoint-sha256 "$(sha256sum "$CP" | cut -d ' ' -f1)" \
        --split development --output "$EVAL_OUT/$(basename "$CP" .x369)" || break
    done

Verify CP256/CPFULL against the accepted checkpoint hashes before invoking. No new source implementation or execution claimed by this ledger update.

## 15 December — same-boot supervisor sampling-gap disposition

The 09:20 resident discovery attempt reported an initial KWin observation gap
after long host validation. This is a different refusal from the previous
Python-only and RADV SIGSEGV cases. The existing supervisor latch prevents
blind continuation. Move the first timed KWin sample under supervision,
after the second expensive validation, immediately before spawn. Do not
increase the gap threshold or falsify missing samples.

The new [same-boot observation-gap owner](../scripts/x369_supervisor_gap_requalify.py)
accepts only one exact same-boot supervisor termination marker for an
independently observed reaped resident child (SIGKILL, non-deadline).
Require the actual original display-progress.json with an initial
before-to-during sampling gap, exact original journal capture, retained
boot authority, no kernel faults or coredump, present empty KFD inventory,
and current positive progress of the same KWin client. The old marker
does not encode the primary error; the display evidence and operator
acknowledgement distinguish this case, not a generic supervisor marker.
If any evidence is absent or inconsistent, stop and inspect. Do not
rewrite the historical report. This is residual-risk operational
admission, not a proof of physical retirement or successful prior workload.

Run under the existing local operator, in the actual clean checkout, using
the existing authenticated KWin reader. Locate the display-progress.json
belonging to the failed 09:20 attempt, not a later or unrelated run.

    sudo -v
    python3 -m scripts.x369_supervisor_gap_requalify \
      --marker "$HOME/.local/state/x369/device-leases/0000:01:00.0/supervisor-fault-5693939c3afa4dc782d1e97c43c14e2b.json" \
      --display-progress "$FAILED_RUN/display-progress.json" \
      --accept-observation-gap-risk

Use the existing Nix interpreter if that is the checkout's normal runtime.
Both supervisor and ordinary lease locks are held. Exact original state,
marker and display/journal bytes are retained in a fresh archive; the old
latch is moved only after the new state is durable. The next child still
requires the original monitored boot and closes the journal gap under
the normal supervisor. No manual deletion, device reset, or reboot.
Regenerate the display plan for the new exact committed source head before
resuming discovery. Do not reuse a plan bound to the old checkout.
CPU test sources added, not GPU execution or physical qualification.
