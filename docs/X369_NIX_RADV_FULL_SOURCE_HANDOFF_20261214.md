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

## One-shot performance comparison (explicit repeat, not additional learning)

The existing accepted core 0a89656d52f440f2afa4b08d5dbfb1b5c013562e supports a single complete prefix packet of up to one million windows. The new Leech-only comparison mode bounds itself to the previously acquired 131072 windows; it does not require changing or rebuilding the accepted core. The histogram input remains 1008 bytes and output 2268 bytes. The existing 567 class loss entries, GPU queue/fence ownership, and final independent full-source parity/replay remain unchanged. There is no per-range planning, resident allocation, merge, or artifact loop. The sealed registered histogram is consumed directly. The isolated output is a benchmark, not a new training continuation or duration acceptance; never overwrite the original checkpoint. Compare the final table with the preserved full-source table when available. Report source plan, device submit-to-fence, resident create/run/close, terminal replay, and child wall separately. Do not interpret histogram-equivalent observations per second as sustained general neural training.

Use the same accepted core, host receipt, prepared source, Nix runtime and observer arguments as the prior successful display-active credit run, with the new Leech checkout. Remove all campaign duration/prior/bridge arguments; set --credit-windows 131072 --credit-one-shot. Register with --prepare-display-plan and existing ICD/driver/hash flags in a fresh directory. Execute with the same one-shot arguments, a fresh output directory, --display-candidate and its exact SHA, and existing explicit residual-risk consent. Never reuse the candidate if the actual lease has changed. The output is display-benchmark-accepted.json, not display-accepted.json; it cannot serve as the ordinary campaign or generation predecessor. No CI, no Schaka, no repeated qualification of the already accepted core required by this source-only runner change. Current physical admission and normal observation still apply. Physical speed remains unmeasured.

## 60k target-token acquisition and compact source

Operator-reported d3c05f41 host gate 33/33 (receipt 8f552c6c23991e4218a361f5365040d086b4c0165d5f372af2599207b8fcebfd) and one-shot native GPU run passed, zero faults, exact previous credit/checkpoint hashes and unchanged metrics. 4.291 s end-to-end, 0.363 s source planning, 0.0247 s resident lifecycle, 2.233 s terminal verification, 0.259 s original replay, 21032 original forward calls. No new training claim. Accepted d3c05f41 remains available independently of this new source transport.

For fresh original prepared token splits, add --compact-missing to the existing --ablate --transported-history exporter command. Only explicit all-missing, two-step V2 is admitted; each reset window is 5 or 7 bytes. No repeat support zeroes or redundant middle token. The unchanged original splits and hashes are preserved, new physical split hashes are bound into the manifest and training identity. Use dashiCORE ca0ccc0f7c0611003f9f1d65decdff2b9bdbe2a7 or its descendant with a fresh host gate. Prior checkpoints remain bound to the old manifest; use a new independently prepared source and fresh checkpoint, not a renamed old identity. The existing one-shot 131072 window gate and core one-million-window bound remain; larger genuine source capacity is a separate bounded extension. The new transport is source implemented, not yet physically qualified. See [exporter](../scripts/x369_parallel_corpus_prepare.py) and [regression](../tests/test_x369_parallel_missing_control.py).

## Model quality first; larger compact source

Candidate core a7c207fe88fdba382654ca90021c37490c8fe578 reuses the original train-only context evidence owner for actual V2 checkpoint prefix evaluation. Use the existing CPU evaluation command with `quality` instead of `evaluate`, omit `--split development` (fixed development split), use fresh output paths and the new accepted core head/host receipt. Run on both existing CP256 and CPFULL with the original prepared source and tokenizer; no new GPU replay required. The two JSON reports include matched majority/bigram/two-token baselines, native and hybrid exact accuracy, unseen contexts, invalid counts, per-position accuracy and deterministic 32-token rollouts plus repeated-state/unique-token counts. Do not promote the candidate on validity or training improvement alone. Use development exact gain and inspect actual decoded samples; heldout remains untouched. The hybrid is a separate reset-context consumer, not continuous recurrence equivalence or a new neural objective. All chosen values are original valid codewords, evidence counts only metadata. Native compilation and actual development metrics remain pending.

The explicit one-shot cap now matches the existing native one-million-window bound (larger than 131072 requires freshly prepared compact X369PARALLEL2M). Same shader payload and arithmetic scope, no loop/dispatch enlargement. Larger physical source qualification is still open. Use reviewed genuine source batches through existing [Git acquisition](../scripts/x369_git_corpus_acquire.py), [union/admission](../scripts/x369_corpus_union.py), and original tokenizer/window preparation; keep split isolation and exact provenance. No fabricated additional examples, no reuse counted as new data, no raw workstation source acquisition by this commit. One million two-step windows yields at most two million target tokens, not the projected 18–108 million; streaming beyond native bound is still unpaid. Current 90-second runner and terminal timeout are retained; measure before increasing. Already accepted d3c05f41 stack remains available.

## Direct whole-token coefficient learning

Core [5ae76574](https://github.com/chboishabba/dashiCORE/commit/5ae76574470a31d6e890b85de9ac778642ae1996) adds a third quality report, `x369.joint-quality.v1`: native original-coefficient candidate, not a contextual lookup replacement. It maximizes exact whole-token hits by coordinate updates to the original 81-class per-digit relation, with trit loss as a secondary objective. Two legal seeds at most; four sweeps; no global optimum claim. The vocabulary separator computes the exact maximum readout on every legal reset pair, so the candidate cannot emit an invalid address in that declared domain. It lifts actual original coefficients and checks original bank score and native forward replay. Compare actual development accuracy against native, contextual, bigram and majority baselines and inspect generation/repeated states. Original continuous recurrent execution is not changed. Use the existing quality command with the new core head and new host receipt; optionally add `--tokenizer /actual/original/tokenizer.model` to publish local `decoded-samples.json`, bound to the original manifest tokenizer hash. No tokenizer retraining or guessed token mapping. No GPU replay required for evaluation, no production promotion. Current full-source checkpoint and raw development split remain operator-local.

## Actual quality result: diagonal obstruction and projected context experiment

Operator reports 13e31ddf host acceptance 33/33 and development evaluation on both existing checkpoints. At full checkpoint native 57/16128, majority/joint 893, bigram 4798, contextual 5441, two-token backoff 5723. Joint output collapsed to 2008. Contextual unseen contexts 2/619, unseen windows 344/4699; decoded sample enters five-token cycle. These are operator-supplied figures, not retrieved local receipts. Do not promote validity or throughput to language quality. The reported 344/4699 unseen-window score must be read with its actual report field; the older audit's repair-only metric and new context fallback differ.

The next core [85976871](https://github.com/chboishabba/dashiCORE/commit/85976871381d6ee32e68ddbdc95dbc7a280cd0b7) adds projected-quality: fixed current-token identity plus categorical one/two-trit projections of the previous token, selected on disjoint training-only context groups and used only for unseen context; exact observed contexts and unsupported projections use existing two-token backoff. Compare against that baseline overall and on unseen contexts/windows; internal selection score is not independent validation. Original native/joint/contextual reports unchanged. On a planted categorical relation the independent Python reference recovered digits 0,2, improving 4/56 fit-only baseline held-context hits to 56/56. No actual language improvement claimed. The decoder accepts this fourth report with the original verified tokenizer. If SentencePiece is absent in RADV Python, keep inference in the accepted native closure and decode locally using an environment that already has SentencePiece, or mark .vocab piece concatenation approximate. No GPU run required. Longer-context acquisition must use original admitted pre-reset arrays, not concatenate shuffled reset windows. Full learned cross-site recurrent geometry and realistic longer-context generation remain open.

## BIDI exact remaining history lemmas (forward <-> requirements <-> backward)

Core [c148ab63](https://github.com/chboishabba/dashiCORE/commit/c148ab630bb00a3de6f179e47e674e554333784e) adds a bounded native causal history assay. The original all-missing V2 learner and accepted 60k target-token/s checkpoint are unchanged. This is a new host-side consumer, not an equivalence to the original TaskModel. Original Leech-LILA Anatolii Kornienko DOI 10.5281/zenodo.18784424. Reuse Agda master [X369WholeSourceIndexedTransportExact](https://github.com/chboishabba/dashi_agda/blob/9f1bbba7f0c11f1bff65991bdb8cb3855984398b/DASHI/Cognition/PNF/X369WholeSourceIndexedTransportExact.agda) and [ConsumerIndexedResidualRefinementExact](https://github.com/chboishabba/dashi_agda/blob/9f1bbba7f0c11f1bff65991bdb8cb3855984398b/DASHI/Core/ConsumerIndexedResidualRefinementExact.agda). Their exact consumer collision theorem motivates a necessary distinction; observed next tokens need not be deterministic functions of bounded history. The integer empirical debt identity is separate: sum child count tables equals parent; sum child modes >= parent mode. Fit-only gain is necessary for this receiver, not population generalization. Strict held-asset gain selects the residual; actual independent development is the test.

1. **Source BIDI:** history-prepare reopens the original local-token-windows provenance and NPY arrays, preserves each original row and asset/position, hashes actual binary and refuses overlap or asset crossing splits. History is reset only at original row boundaries. No claim of cross-row chronology or lineage-level held-group separation beyond original admission. Output X369HISTORY1 with group u32 and chronological u16 token addresses.
2. **Forward edge:** bounded eight-token chronological state; original token code addresses; exact two-token and longer suffix controls; earlier categorical trits and paired lag trits refine immediate-context fibre. Missing older positions remain distinct from zero. No float parameters or numerical token similarity claim.
3. **Backward edge:** exact finite target histograms with mass reconstruction; nonnegative empirical split gain; strict improvement on train-only disjoint asset groups, refit after selection; no development target enters fit. Original target address read only after causal context constructed.
4. **Requirements / open:** actual independent development paired gain/loss over same-source two-token and longer-suffix controls, unretained-suffix performance, repeated-state and decoded 32-token samples. A new source distribution means 35.49% is historical context, not directly comparable. Population generalization, longer history beyond eight, recursive refinements, reusable learned native F/T cross-site lowering and GPU execution remain unpaid. No new model-quality claims until actual execution. Resource budget counts logical observations/features, not wall/memory proof.

Run `python scripts/x369_native_corpus_run.py history-prepare --windows ORIGINAL_ADMITTED_NPY_DIRECTORY --provenance-sha256 ACTUAL_HASH --output FRESH_HISTORY_PREPARED`. Use the original directory that produced the two-step prepared corpus, not the latter's shuffled reset stream. Then `history-quality` with the existing core/head/preflight/prepared/hash/output arguments, no checkpoint or split flag. Defaults 4M cells/300M work/16 scope; 90-second timeout. Optional original SentencePiece tokenizer only if installed; otherwise raw sample IDs retained. Native host gate must pass on the new core. No GPU run required. Actual development result not yet available.

### Exact remaining BIDI cut after packed lowering

Current core candidate [a9944ba2](https://github.com/chboishabba/dashiCORE/commit/a9944ba2b47c05c235f0092e99b16c4de4a58562) supersedes c148ab63 for the new host assay. Original codebook equality is checked for every vocabulary address. Learned one/two-trit residual leaves now execute through original Field::choose packed SWAR, with missing a separate fourth branch. Every development and free-running output is compared to the categorical reference; signed paired gain identity is checked. Independent Python finite reference executed 4000 split/mass controls, planted two-lag held group exact 2/18 -> 18/18 and unseen external address combinations 9/9; no natural-language gain inferred. Core native host gate and new Python exporter tests are source-written, not executed in author environment.

Remaining payment ledger:
- H1 source: original NPY/provenance reopening and group-preserving native wire transport implemented; actual local source manifest and build acceptance unpaid.
- H2 forward: eight-address shift state and original packed ternary conditional readout implemented; native parity and complete recurrent learned F/T transport unpaid.
- H3 backward: exact child-count reconstruction and optimal split gain derived/finite reference tested; actual learned split selection and internal asset-group support unpaid.
- H4 common: independent same-source development signed gain over exact two-token AND long-suffix controls; unseen/unretained history distinction and coherent decoded samples unpaid. Strict training validation is not a population guarantee.
- H5 persistence: learned residual graph serialization and exact reopen, recursive refinement/cross-site F/T integration, resident GPU execution, scaling and longer than eight history unpaid. No silent replacement of accepted checkpoint.
- H6 corpus: genuine new reviewed source capacity remains open; first test this expressivity change on existing original arrays to separate source quantity from architecture. No repeated GPU benchmark needed.

## Chronological acceptance and signed fusion

Operator reports host 33/33 on a9944ba2 and original chronological TinyStories source 258048 train transitions (2625 asset groups), 16128 development transitions (214 groups). Geometry 7104/16128, two-token 6913, longer-suffix 7184; +191 signed gain over two-token, +130 unretained-suffix gain; 908 learned fibres / 207 cross-site; 16128/16128 packed parity, 9/64 repeated-state prompts. Approximate .vocab decoding produces multi-sentence English fragments. Do not claim natural-language competence or independent receipt inspection. This passes the matched two-token floor, not the long-suffix floor.

New core [1904653d](https://github.com/chboishabba/dashiCORE/commit/1904653d353d406ca53012c87f50d91459c99ba0) adds history-fusion-quality. The independent gate group (asset index mod 5 = 0) is excluded from the shadow model including its own feature-selection groups. Signed correction/regression is charged by categorical suffix-depth/support and geometry family/leaf support strata; admit geometry only on strict net gain with >=8 disagreement observations. Freeze gate and refit existing model on original train, then evaluate development. The selected gate's internal result is not independent and refit transfer is not guaranteed. Both original controls retained; packed parity and signed identities required. Reuse /var/tmp/x369_history_prepared_2e89501d, its actual manifest SHA, new host gate, same command flags as history-quality except subcommand history-fusion-quality and fresh output. Defaults 4M cells/300M work (shadow plus refit); 90s timeout. No GPU replay, no new source export needed. Native regression and actual quality remain unrun here. The gate is a bounded readout weld, not full learned recurrent F/T integration. Remaining P0: beat longer suffix on actual development, unseen-history gain, persistent learned state and F/T lowering, sustained coherent generation, genuine corpus extension.

## Persistent recurrent port weld — 14 December

Core [57e2526f](https://github.com/chboishabba/dashiCORE/commit/57e2526f4046c2e30a969b198fc6fb52c96de271) compiles the accepted history geometry to original native F/T ports (same learned leaves, same exact host fibre choice). F uses original Gather/Choose/Literal on pre-input packed history, T is a fixed Gather/Choose chronological shift. Host still dispatches the immediate-context fibre; this is not learned T or a resident GPU network. The 384-site field stores eight chronological lexical slots each with independent presence (64 sites at current 2048 vocabulary); padding remains canonical zero. Native execution compares all development predictions and chronology to accepted reference, reconstructs live state at mid-row and mid-generation, and measures 32/128-step repeats. The canonical X369HMODEL1 checkpoint preserves frozen inference geometry and selected leaf counts, not enough discarded training relation to continue fitting; no migration from V2. Reopen does not read training bytes. New runner validates source/core/receipt/checkpoint hashes and exact report parity before publishing a PASS receipt; failure leaves no accepted checkpoint receipt. No new GPU work. No actual native compile/run in assistant environment.

Use existing prepared source /var/tmp/x369_history_prepared_2e89501d and actual manifest hash. After new core host gate, use history-persist-quality (same arguments as history-quality, fresh output, no checkpoint). It writes history-model.x369 and emits original and native recurrent quality reports. For independently reopening, use history-reopen-quality with fresh output, --checkpoint /actual/persist/output/history-model.x369 --checkpoint-sha256 ACTUAL_RECEIPT_HASH; same prepared manifest, no train stream consumed. Optional original tokenizer if installed, first 32 tokens decoded; 128-step metrics are separate. Preserve the previous signed fusion experiment and accepted dashiCORE a9944ba2 result. The new checkpoint freezes only that established geometry, not untested fusion. Current unresolved terminals: fusion quality, true learned transition and dynamic device fibre routing, recursive deeper histories, persistent full backward credit and continued learning, coherent longer generation, larger actual source. Do not count prior 60k acquisition as speed of this model.

## Ready for native qualification: consumer-relative recurrent T

Core [d19182bb](https://github.com/chboishabba/dashiCORE/commit/d19182bbffb45c869fdaec3ec4bcab6b89c56a06) supersedes b9e57e3f for the persistent geometry run. No new command or source export is needed. The selected geometry's exact backward liveness union determines the chronological retention mask, preserving complete routing slots, every required digit and presence along its predecessor chain. Native T uses existing Gather/Choose/Mul; F remains the established learned conditional consumer. Reference output and projected state parity are checked at every development transition and generated state. Reopen uses the frozen model and no training bytes. Actual retained/full history sites and per-digit ages are reported and checked by the wrapper. All 64 sites may remain live for the actual model; do not infer a reduction in physical 384-site payload or claim learned semantic dynamics. Exact suffix/fusion requires separate dependency closure and is not silently substituted. Independent local bitmask reference: 12288 state transitions, 198144 required-coordinate checks, 768 byte reopens across 96 synthetic profiles, all passed. Native tests and actual operator run outstanding; no compiler available in assistant environment.

Qualification order: new core host gate; history-persist-quality using existing /var/tmp/x369_history_prepared_2e89501d with actual manifest hash, fresh output, no checkpoint; then history-reopen-quality with the published model path/hash and fresh output. Expect original 7104/16128 exact if identical source and acquired geometry; full parity 16128 and matching reopened reports. Report retained/full sites, maximum lags, checkpoint SHA, and 32/128-step repeated states. Signed fusion command is separately available but its quality is still unmeasured; do not promote it in this run. No GPU benchmark needed. Remaining learned semantic T, dynamic resident routing, continuation credit and natural language quality beyond this bounded consumer remain open.

## Qualified persistent model and beyond-window event memory

Operator reports d19182bb + 29276e6f host 33/33 and persist/reopen both PASS; receipt 792f0bfab730d76b39271a79c66139df46b719834a75d7bc7f29b5d928058c98, identical stdout 2c624a00568d1712ca1bbc5fd2070fea62d26e035c9989c6f4e654b1fa2964a4, frozen checkpoint 5066025 bytes SHA 23250ef9641b2e6a5e5157b1108bdee7e6eeb10b3bcb16bbfc64d83452f9793b. 7104/16128 exact, F/T and projected parity 16128, reopened 256 rows. All 64 sites retained. 9/64 repeated-state prompts at 32; 64/64 at 128, unique sums 1436 and 1626. Original evidence supplied by operator; local files not independently inspected. This closes native frozen inference parity, not continued learning or useful long generation.

Core [a2350efd](https://github.com/chboishabba/dashiCORE/commit/a2350efd1f61be56710ac333f008bbd1b21647a8) implements history-event-quality: three explicit categorical last-evicted-token memory banks (triggered by original radix digit zero), backward train-only held-group signed credit chooses register/digit relationships; only selected banks live in native T. F reads the updated bank through packed Gather/Choose, existing geometry as fallback. The fixed trigger family is not a general learned semantic transition; the chosen dependencies are learned. No extra clock or noise. True repeat metric uses a forward-closed consumer quotient of original eight-token history and selected event digits (with missing); physical state repetition separate, plus matched repeated output 8-grams and distinct token counts. Actual native qualification and language-quality improvement are open. Independent Python reference 12288 transition, 129024 digit/presence and 768 byte reopen checks PASS; native gate includes planted older-than-eight external source test. No event model checkpoint publication yet. Existing qualified frozen checkpoint unchanged.

Run new host gate, then history-event-quality (same flags as history-quality, existing /var/tmp/x369_history_prepared_2e89501d, actual manifest hash, no checkpoint, fresh output). Default 4M cells/300M work/16 scope, 90s. Compare matched 7104 geometry, 7184 long suffix, report signed gains/losses, selected fibres/banks/digits, parity and 128-step consumer-quotient cycles and repeated output 8-grams. No claim of improvement without these actual measures, no GPU run or source export needed. Previously implemented history-fusion-quality still separately unmeasured. Persistent event checkpoint, learned richer trigger dynamics, recursive discovery, continued credit and resident GPU routing remain open.

## Event-memory negative transfer and confirmation gate

Operator reports a2350efd host 33/33 and event quality PASS: 7070/16128 exact versus geometry 7104 and suffix 7184. Gate +788 net, development -34 relative to geometry. 287 fibres/21 digits/3 banks; 16128 packed F/T parity and 256 reopen. At 128 tokens 64/64 repeat states and output 8grams, despite distinct-token sum increasing 1626 to 2146. Do not promote this candidate on diversity alone. Source-local operator evidence, not independently inspected raw receipts.

Core [f09127c6](https://github.com/chboishabba/dashiCORE/commit/f09127c665d84006171b2caac4d3c88ee6d1af2d) adds history-event-confirmed-quality. Three disjoint train asset roles (mod5 2/3/4 fit, 0 discover, 1 confirm); discovery fixes feature and leaf targets; confirmation only refuses leaves, no alternative search or leaf refit. Admit >=8 disagreements with strict positive signed credit, at least two positive asset groups and more positive than negative groups. This is a conservative deterministic filter, not a statistical guarantee. Fallback is exact longer suffix rather than weaker geometry; refitting fallback on full training may change relative credit, so actual dev remains decisive. Same native event T and packed F selection, matched geometry and suffix generation controls including output repetition. No new training source or GPU run. Use existing prepared source and fresh host gate, history-event-confirmed-quality with ordinary history flags; then separately run previously unmeasured history-fusion-quality on same heads if desired. Native build and dev unmeasured in assistant environment. Existing accepted frozen checkpoint preserved. No new quality claim.

## Confirmed event and signed fusion qualification; combined native consumer

Operator reports 6d825fa7 host 33/33 (13159fa93ef9f99c114f98cf7bd8455e60834d8d1663b0f3543ff3394a88720b), both quality assays PASS on original chronology. Confirmed event 44/221 fibres, 48/588 leaves, confirmation +188-83, 7184/16128 equal suffix and +80 geometry, 0/64 32-step cycles, 6/64 128-step cycles vs 17 suffix/64 geometry, 8/64 output 8gram repeats, 4847 distinct sum vs suffix 4877. Signed fusion 7190/16128 (+6 over suffix, 115-109), 25/163 strata, 0/64 32-step cycles. Both 16128 packed parity. The +6 is small and this repeatedly inspected development split is not a final independent test. Operator-local receipts not independently inspected.

Core [e823697c](https://github.com/chboishabba/dashiCORE/commit/e823697cb3f7e32c68b60aeda366801c78c1be61) adds history-weld-quality: both acquired consumers are kept unchanged, exact canonical full-model identity checked; event interventions take priority and fusion intervenes only when event equals original suffix. No new development-selected thresholds. Measures both original controls, signed deltas and overlap/conflict, matched 128-step generation for all consumers. Run new host gate then history-weld-quality with ordinary history flags, existing /var/tmp/x369_history_prepared_2e89501d, actual manifest hash and fresh output. Default work 600M charges both acquisitions; same 4M per-model logical cell budget, 90s timeout. No timing or memory proof. No new corpus export, checkpoint migration, GPU benchmark or heldout inspection. Native compile and actual weld quality remain open. Combined persistence, continued credit, richer learned transitions and resident GPU still outstanding.

## Consolidated architecture / no intermediate operator handoffs

Candidate core 4ac3f5a2 includes shared full-source fitting, disjoint signed fusion/event weld, bounded depth-two confirmed relationship acquisition, X369WELD2 complete inference model, X369ECREDIT1 exact grouped causal observation counts, original chronology ledger, new disjoint asset-group counted continuation, dynamic sparse integer resident generation packet/GLSL source and structural validator, content-bound host shader gate. Native compilation and actual GPU work have not been run by the author. Recursive selection is bounded; counted continuation reselects relationships from retained evidence (no old chronology reconstruction), but still expands counts and is not yet a streaming incremental optimizer. New shader uses a bounded serial device reference, not a SWAR throughput claim. Existing accepted models remain intact.

One coordinated host-only workflow: scripts/x369_integrated_qualification.py reuses the existing host receipt and existing admitted chronological source, persists complete model+credit, reopens without training input and requires identical stdout, performs a whole-asset split/continuation check with exact checkpoint and report equality to one-shot, exports and validates an actual learned 128-step device packet with independent native Port oracle, and rechecks identities. The split is a test on existing train data, not new training. Every stage is bounded by existing 90-second policy and writes an auditable receipt. Status PASS_HOST_INTEGRATED_ONLY is not full production acceptance. Heldout is not read. This is a source-written candidate, not a request to run now. Physical admission and training throughput are separate remaining payments; no additional operator handoff until integrated qualification scope is reconciled.

### Genuine bounded corpus extension (reviewed original source)

scripts/x369_history_extension.py reuses x369_corpus_union.combine and original token-window provenance. First append verifies the old prepared bytes against the actual original NPY provenance; subsequent appends preserve a hash-bound asset ledger. New source batches must use the identical tokenizer/row chart, disjoint reviewed asset IDs/known lineage/group/bytes, no exact normalized window collisions with prior split, stable original train group IDs; append new group IDs only. Development and heldout streams remain byte-identical. Heldout bytes are used only for admission collision checking, never learner/evaluation. The extension manifest binds the exact parent source, actual delta and union. The continuation command requires an accepted integrated or previous continuation receipt, validates actual disjoint union and model/credit identities, and reopens the new model exactly without old training input. Native counted continuation still reselects on retained counts and expands them; current source/cell/work/time ceilings remain and can refuse larger data. Actual additional source data is workstation-local and has not been acquired here. No physical GPU training claim. This owner is part of the consolidated scope, not another intermediate run request.

## Consolidated remaining-lemma ledger (current source boundary)

Exact candidate heads: core [fe243bef](https://github.com/chboishabba/dashiCORE/commit/fe243bef17ddf774ceaa15f5187b517c265fdc12), Agda [b31616b1](https://github.com/chboishabba/dashi_agda/commit/b31616b1797db5e5258acda4f54721b65074c3c3). These are isolated research candidates, not merges into the qualified production heads. Preserve the previously qualified checkpoint and its receipts.

| Requirement | Source implementation | Acceptance boundary |
|---|---|---|
| Shared forward/history/event/fusion geometry | One shared full-source fit; disjoint event/fusion weld; bounded depth-two confirmed refinements; original packed Port execution | New combined native build and development results open |
| Backward credit | Exact grouped causal observation counts; canonical disjoint-asset merge; independent fit/discovery/confirmation; reselect on merged evidence | Actual native one-shot versus continuation parity open; count expansion and full reselection still required |
| BIDI | Signed base/recursive residual accounting, input-indexed future quotient contract; attached Agda proof source | Agda typecheck and concrete interpretation open; no Lean mirror or unrestricted learned transition theorem claimed |
| Persistence | Complete combined inference X369WELD2, counted X369ECREDIT1, original chronology ledger | Actual native serialization/reopening and continuation tests open |
| Resident generation | Integer sparse routing shader, numeric table export, independent native oracle, structural validator and existing ResidentX369 adapter | Shader compilation, supervised new-model display admission and physical readback parity open; old display scope does not authorize this new model |
| Resident training | No new physical training implementation claimed | Device acquisition/selection and bounded streaming weighted credit open; original fixed-source throughput is not transferable |
| Larger corpus | Reviewed disjoint source extension admission and stable original asset groups | Additional genuine corpus has not been acquired; existing 2M source/credit extent and work caps remain |
| Qualification | Consolidated host persist/reopen/continuation/packet workflow and native gate regression source | Native toolchain unavailable here; physical qualification and 5/10/30-minute campaigns for both learners remain open |
| Language endpoint | Preserve measured controls and compare combined recursive candidate | Actual combined language results, independent heldout and sustained generation open |

Executed independent reference script: core Git blob 75628b95e047f718dcef306ca60db88a36c615e6; 6144 packed transition comparisons, 6144 nested-selector comparisons, 384 byte reopens, 128 disjoint ledger unions, 1024 signed composition cases PASS. These are finite Python references, not compiled Rust, Agda or GLSL execution. No CI. No claim that the bounded categorical extension is equivalent to original 369 GELU dynamics. Do not request an intermediate workstation run; this is an integrated source milestone with the terminal physical and sustained-learning obligations explicitly still open.

### Supervised combined generation admission (source-written)

The richer-model generation path uses an explicit paired --weld-qualification / --weld-qualification-sha256 scope. Requires the complete integrated host predecessor for exactly the same source and host gate, exact combined checkpoint/credit/report bytes, unchanged train/dev identities, and exact new shader validation. Registration and execution reuse the existing independent display/runtime/lease/observer, residual-risk approval, bounded fence and actual native output/history readback owners. A distinct weld-generation receipt cannot serve as an old credit-campaign generation bridge. No headless shortcut, automatic submission or relaxed lease requirements. The host gate and actual physical qualification have not been executed here. This is resident generation admission source, not a resident training campaign implementation.

### Supervised device discovery and genuine disjoint-source continuation

Explicit --weld-discovery with the existing paired generation source/checkpoint arguments and --weld-qualification pins a complete integrated host predecessor; no prompt/steps. Optional --weld-parent-prepared admits a genuine new history extension using the original reviewed union/source admission, exact old counted checkpoint and disjoint delta. Fixed-source dispatch is explicitly counts_as_new_training=false. Registration seals the actual weighted candidate packet, not reference scores. Supervised child uses the exact existing display/runtime/lease/observer path, one bounded integer GPU dispatch and actual table readback, then native full-score replay and checkpoint publication. A new distinct history-device-discovery receipt is only published after independent process return, display progress and physical readbacks; it cannot serve as an original parallel credit/generation receipt. The existing history extension owner can consume this exact checkpoint/credit lineage. No automatic submission or bypass. Host CPU fitting/confirmation/reselection and native replay remain; no sustained training speed or fully device-resident model claim. Actual new source and physical qualification are not yet measured.
## Weighted-to-device training weld — consolidated boundary

Core [6ab68d93](https://github.com/chboishabba/dashiCORE/commit/6ab68d93226de9ec1ea2dea781dd85d917ba368b) implements weighted acquisition without multiplicity expansion through history/fusion/event/root/child fitting and signed confirmation, streaming chronological folding into the exact counted relation, device-backed root and recursive signed discovery reduction and full native score replay, including genuine disjoint-source device continuation. The host qualification now records actual distinct and logical observation counts and seals the exact learned discovery packet together with the generation packet. Fixed-source device discovery reuses the sealed packet and requires byte-identical final model/credit; no claim of new training. New-source discovery requires an admitted exact delta and original group provenance. The device has actual score arithmetic but the current fit, independent confirmation, fusion and canonical selection/replay remain host-owned. The current source mass, logical work/cell bounds and full relationship reselection remain; this is not a fully resident optimizer or unlimited streaming capacity.

Local independent reference actually executed: 4224 weighted fit/leaf cases, 15457 scalar/expanded/64-lane signed score cases, 4224 independent group confirmations, 192 winner comparisons, 2M mass edge PASS; core test Git blob 9b6a71c1ba6d8b91a90c17993fda5a26f515c43f. Native Rust and shader compilation, exact real-source device packet parity, actual additional source data and sustained campaigns remain unmeasured. No CI. The original R4 GELU donors (Docs/roadmaps/X369R4GELUParityChartHistoryMaxCut20261117.md and Docs/LeechGELUParityHistoricalSafetySteelman20261031.md) prove the real scalar odd/even decomposition, full biased signed expert conjugation and conditional error propagation; they do not identify the categorical recurrence with the original learned GELU network. No replacement gate or equivalence claim is made. Preserve existing qualified baseline, no intermediate workstation handoff requested.

## Exact local full-model continuation / consolidated qualification

Core [277c798c](https://github.com/chboishabba/dashiCORE/commit/277c798c3e4d8e473a85cd8a8fe3126fada4c070) adds history-credit-extend-local. The admitted prior model and counted evidence must both match the previous source receipt. Native derives affected two-token keys from actual new groups; unchanged full-geometry fibres reuse the selected feature or the previous decision not to refine. Recomputes exact counts, support and selected-feature validation metrics, verifies retained bins, recomputes global backoff/suffix data and all shadow fitting/event/fusion gates. Full canonical checkpoint, credit and dev stdout must equal one-shot in the consolidated qualifier. Genuine host extension now uses the local path only after existing provenance/hash admission. Audit reports affected and unchanged key counts. Logical work bound stays unchanged; no claimed whole-model runtime reduction or fully resident optimization. Existing device discovery continuation still uses global fitting.

Executed independent local Python fixture: 320 fibre comparisons, 192 unchanged selected fibres, full feature searches 14720 -> local 6080, all exact. Git blob e07a68769982a4ea1f8b0b32a47173b26fa626c7. This is a synthetic operation-count result, not actual language/GPU performance. Unrepresented shadow keys can depend on global fallback; eligible confirmed event fibres have fit support and can admit a narrower local theorem, but their rejected proposals and fibre-level audit metadata are not yet persisted. Native/GLSL/Agda compilation unavailable here. Complete resident fitting/confirmation, actual new data, original GELU equivalence and sustained training campaigns remain open. No additional intermediate workstation run requested.

## Local shadow, confirmed-event and device continuation

Core [48ea67ae](https://github.com/chboishabba/dashiCORE/commit/48ea67ae0f1bc954af30b4c60dd9fe04faa8ab55) now persists both fitted shadow models and exact additive metrics for all eligible event fibres (including no-winner/refused cases) in X369WELD3. Earlier experimental v2 is intentionally not migrated; no change to old qualified frozen history or original parallel checkpoints. Full geometry, event-fit shadow and fusion shadow reuse unchanged pair selections. Eligible event fibres have fit pair support, and each suffix key contains the same pair; unchanged fibres therefore preserve discovery/confirmation fallback. The native learner also checks each such fallback and mass. It reuses the corresponding accepted decisions, rejected-decision accounting and recursive child audits. Global fusion strata are still pooled/recomputed, including unrepresented shadow keys. Logical budget accounting remains the same as one-shot. Actual host and device qualification unrun.

Genuine supervised discovery continuation now calls history-local-discovery-plan and history-local-discovery-commit with both admitted prior model and exact counted credit. Only affected eligible fibres emit GPU candidate requests. The independent full-plan commands remain controls. If no eligible new requests remain, native device planning refuses; the exact host continuation is the correct path for such a delta. No artificial device work or throughput credit. Native test source pins nonvacuous unchanged accepted-event and refusal accounting plus exact one-shot snapshot equality. Existing consolidated qualifier also verifies local continuation against one-shot. Fully resident fit/confirmation and scalable global credit selection, original GELU equivalence, genuine larger source and actual sustained campaigns remain open.

## Current local-credit closure / candidate boundary

Core [8d0afcc4](https://github.com/chboishabba/dashiCORE/commit/8d0afcc4be59cc28dadb62b931cbe8d4b8e6ce0f) supersedes the intermediate 48ea67ae source. WELD3 also retains pair-indexed signed fusion credits (positive, negative and tied); global strata are their exact sum. The admission predicate still runs on that global sum, never the sum of local decisions. For an untouched pair absent in the fit shadow, neither an exact suffix nor a refinement exists, so both consumers use the same backoff and signed contribution remains zero even when global fallback changes. The local path therefore skips feature search in unchanged full and shadow geometry, skips unchanged eligible event root/recursive discovery and confirmation, and reuses unchanged signed fusion contributions. Rebuilds shared counts, scans retained evidence and recomputes global gate decisions and suffix accuracy; logical limits unchanged. Actual GPU discovery continuation emits only affected eligible event requests. Full native and local checkpoints must be identical, including audit and credit. No new actual source, speed or physical execution claim.

Executed independent local references (exact published Git blobs verified): event locality 160 fibre comparisons, 96 untouched root proposals, 96 untouched recursive relationships, 93 refused root leaves; fusion locality 64 cases, 192 reused nonzero pair credits, 41 changed global admission sets, 64 absent-shadow zero-credit controls. All exact finite-reference checks PASS. Both scripts now required by the supervised discovery preflight. Native Rust, Agda and GLSL toolchains unavailable in author environment, so compiled implementation and physical qualification remain OPEN. The remaining full-product blockers are device-resident fitting and group confirmation (currently host), retained statistics with bounded streaming capacity rather than full retained scan, original learned GELU interpretation, larger genuine source, end-to-end measured language and sustained 5/10/30-minute training. No additional operator handoff yet.


## Group-confirmation device arithmetic and transactional delta admission

Core [70035950](https://github.com/chboishabba/dashiCORE/commit/70035950ea3b9016df01b0c2fa7a1aa70510973c) extends the original weighted discovery dispatch to score frozen root leaves separately in each original confirmation asset group; recursive child leaves request both suffix and frozen-parent baselines. Existing integer shader, native independent replay and unchanged group acceptance predicate. The new `group-confirmation-reference` host gate is required before supervised discovery. Existing packet caps are unchanged; additional requests may legitimately refuse a large packet. Reference actually executed: 12,672 confirmation cases, 89,926 exact group scores, 6,336 dual-baseline cases plus refusal and 2M mass controls PASS; exact core blob 7e345687b2c84d582f4396644a0ec2c65ee62b3a. Native corrupted-score rollback and simulated device replay tests written but uncompiled. Original group/fibre indexes now maintained from exact credit (checkpoint format unchanged), and staged extension only publishes retained credit after successful validation. The full learning relation still scans retained observations; no GPU fitting or fully resident optimizer claim. Old admitted models and all physical admission guards preserved. No physical run, new corpus or language quality claim; no intermediate workstation handoff.


## Integrated affected-fibre and raw device fitting tranche

Core [7959da43](https://github.com/chboishabba/dashiCORE/commit/7959da433973b12b12a30eb6fe622da3cd4b6568) reopens only old observation ranges for affected pairs during local continuation, after canonical ECREDIT1 reopening. Full geometry/event-fit/fusion-shadow additive global/one-token marginals update by delta; old local audits subtract, new local audits add, pair/suffix/refinement tables replace affected entries, event refusals and fusion strata reuse untouched evidence, and global fusion decisions recompute from all signed contributions. No full retained observation scan in incremental learning after reopening; serialization and marginal reconstruction on reopening, model cloning and global aggregation remain host work. Exact one-shot reference preserved. Device fitting/validation now shares the actual original u17 history/event addresses across all candidate features via the v3 packet, with signed discovery and independent root/dual-baseline child confirmation on the same dispatcher. Native receiver independently verifies every histogram cell and score, then applies original selection and tie rules. No fully resident optimizer claim. Physical packet caps remain unchanged; real-source request count, visits and capacity remain open. Independent references actually executed: 67,852 histogram cells, 864 exact model fibres, 432 affected range queries, 432 untouched fibre reuses, 255 changed existing fibres; 4,608 raw addresses, 52,608 feature projections, 1,286 raw weighted cells. Exact Git blobs 56ea28f466972c76fbcce1b0b37dba07ce09fa83 and 879c9325c6ccd762936ff6ed9b8b7484acdf42fc. The extracted actual v3 validator function also passed one mixed packet and 14 malformed-packet controls locally. Both new reference gates required by supervisor. Native and shader compile unrun; physical admission unchanged. No new source, language quality or training speed claims. Original R4 biased GELU transition cannot be identified with this categorical learner absent actual checkpoint and consumer/output/transition congruence evidence. No intermediate workstation run requested.

## Bounded discovery page composition / admission repair

Core [3c1beca1](https://github.com/chboishabba/dashiCORE/commit/3c1beca1d839c5dcdf5dde97a08cfbbc21b9ee0e) introduces native ordered request paging. A complete logical request and its original row span stay intact; identical spans reuse the page-local input; logical request order is preserved exactly. Existing physical limits remain per page (1M rows, 65,535 requests, 100M visits, 24 MiB); aggregate limits are 64 pages, 262,140 requests, 400M visits, 96 MiB binary payload, and 4M retained planning rows. A single oversize request is still refused. This does not increase the 2M counted evidence mass or provide unbounded source capacity. Single-page packets remain v3; multi-page plans seal a bounded v3 page envelope. No host score addition or per-page winner selection. All pages must validate before admission, all actual page readbacks are concatenated in original request order and the existing native full-score replay runs once before publication.

Fixed two stale display admission checks that hardcoded v1 even though the producer emits v3. Registration and execution now use the same preflight-bound validator and exact page/count extent. Supervision retains the same admitted device/queue and original fence timeout per page; each page must complete and close before the next. Physical receipt requires all registered submissions/fence waits and the independent original full-score replay. Device buffers still rebuild per page; persistent statistics, device-owned selection, conditional discovery staging, exact GELU interpretation and actual native/GLSL/Agda and physical execution remain OPEN. No additional workstation run requested. No changes to prior qualified artifacts or existing physical admission guards.


### Reconciled pre-run exact remaining cut after page acceptance

Current core candidate [522ffe49](https://github.com/chboishabba/dashiCORE/commit/522ffe4932eb5c476a586e52869906b9197f0733), Agda attachment [1865233a](https://github.com/chboishabba/dashi_agda/commit/1865233a0ee6c9ebb76f7cee7949f23252a2bcaf). Native replay entry points (full, counted continuation, local continuation) and binary readers now share the 262,140 logical score row cap; the 65,535 per-dispatch cap is unchanged. The previous stale v1 display checks are replaced by the same page validator at registration, re-admission and supervised execution. Page scope and fence coverage are included in acceptance.

Independent local Python run using the extracted actual packet validator: three positive envelope/boundary cases, eight negative envelope/boundary cases, 65,536 ordered original request/span/score comparisons across 10,901 remapped pages PASS. The reference is attached to the existing raw-fit host gate. Rust page tests are written but not compiled; actual repository-wide native, shader and Agda checks and physical multi-page acceptance remain unrun. No CI. No physical training or speed claim.

| Remaining obligation | Exact boundary |
|---|---|
| Logical request paging and aggregate replay | Source implemented; finite reference tested; actual Rust/physical acceptance open |
| Persistent device statistics across updates | OPEN: current pages create/close allocations independently under one lease; no persistent sufficient-statistic storage or delta update on device |
| Device-owned fitting/selection/recursive staging | OPEN: actual GPU count/score arithmetic, but native planning enumerates occupied cells, fits leaves and makes downstream choices before device execution; page composition does not eliminate this dependency |
| Global fusion and transactional device model state | OPEN: retained native replay is publication authority; no GPU-owned update/restore transaction |
| Source capacity and streaming | PARTIAL: aggregate request bound widened under old physical caps; single oversize request still refused, aggregate JSON and planner materialized, 2M counted source mass unchanged |
| Original learned GELU interpretation | OPEN: Agda source adds output/transition collision refusal theorem and ordered-page composition; existing original selected-only inactive-history witness excludes that restricted quotient only. No actual categorical encoder witness on fitted teacher or exact learned equivalence established |
| Consolidated acceptance | PARTIAL: sealed paged-dispatch admission and full replay integrated; actual native builds and physical acceptance unpaid |
| Corpus and sustained learning | RUN: genuine reviewed additional data, 5/10/30-minute campaigns for both learners, independent language quality, sustained generation and throughput |

Proof order: native candidate identity and exact original group roles -> device-persistent sufficient statistics and capacity-aware delta composition -> fitting and signed-selection/confirmation dependent phases -> GPU-owned model publication with independent native verifier -> checkpoint/recovery and the consolidated gated physical run. The original GELU bridge must be explicitly separated from the categorical learner unless concrete source/encoder congruence or a certified approximation is established. Prior original-source attribution preserved (Anatolii Kornienko, DOI 10.5281/zenodo.18784424). No operator workstation handoff requested.


## Resident score-prefix and nonlinear decision transaction — bounded handoff

Current core [3a53d003](https://github.com/chboishabba/dashiCORE/commit/3a53d0034724e9689a2dd4b61f26aa7be5821c5c), prior Agda [1865233a](https://github.com/chboishabba/dashi_agda/commit/1865233a0ee6c9ebb76f7cee7949f23252a2bcaf). One Vulkan workspace retains source staging/scratch and complete ordered score prefix across all physical pages under one lease, then reads the complete score+decision table once after all original bounded fences. Decision pages reference only earlier ordinary scores with strict source/chart/metadata admission; no expected winner is uploaded. Shader now calculates parent/child geometry modes and strict validation winner, root/child event leaf modes, signed root/child selection, original group confirmation, and global fusion reduction/admission from original paired readouts plus admitted untouched fibre credits. Native replay checks every actual score and decision, consumes the actual selected indices/leaves/acceptance bits, and publishes only after complete parity. Packet format has a transport-only count header for the decision suffix. Corrupt, omitted and extra decisions fail native replay; prior physical and lease guards unchanged.

Local Python reference actually executed (test Git blob 3d8f5024345c159dd49e84bb95cf8285dbeca48e, verified identical): 192 geometry cases (155 with selected features), 134,999 score references, 4,096 signed decision cases, 192 event-mode planted fixtures, 11 malformed program refusals PASS using extracted actual validator functions. A truncated decision span was admitted by the first implementation and corrected via complete metadata coverage. Native Rust, GLSL/SPIR-V, Agda and actual Vulkan execution remain unrun in the author environment. No CI.

**Bounded candidate qualification is available now**, not unrestricted GPU-resident training or original GELU equivalence. The new scripts/x369_qualify_resident_candidate.py runs the full existing host gate and integrated persistence/continuation/reopen/packet gate with the pinned core and exact prepared manifest, requiring actual nonempty nonlinear decision coverage. Use the prior original chronological prepared directory (/var/tmp/x369_history_prepared_2e89501d if still present) and original manifest hash; no re-export or corpus reuse counted as new training. In the existing RADV/Nix environment, from this Leech checkout:

    python -m scripts.x369_qualify_resident_candidate --core /actual/dashiCORE --prepared /var/tmp/x369_history_prepared_2e89501d --prepared-sha256 ACTUAL_MANIFEST_HASH --output /var/tmp/x369-resident-qualification-fresh

Optional --register-display plus existing exact --gfx803-observer-root, --gfx803-observer-head, --display-icd, --display-driver, --display-driver-sha256 registers the existing supervised candidate and prints the exact separate execution command. It does not execute GPU work or waive explicit residual-risk consent. Stop on any failed stage; preserve output and old qualified baseline.

Remaining true full-product cut (do not relabel as paid): device-owned adaptive source planning without native occupied-cell enumeration or native downstream candidate preselection; sufficient statistics retained across independent new-source training updates, rather than one logical transaction; streaming beyond bounded source/metadata caps; device-owned transactional canonical model checkpoint construction (currently native replay/publisher); original fitted GELU encoder/consumer congruence or certified approximation (actual original checkpoint still workstation-local); sustained 5/10/30-minute genuinely disjoint source campaigns and independent language acceptance. New device decision arithmetic is not proof of these. Qualification of this bounded candidate is distinct from the requested full sustained campaign and cannot serve as a production promotion.


## 2026-12-15 — full-corpus discovery capacity correction

Operator-reported qualification on locally corrected core 3a53d003 and Leech dcb41a83: host 33/33, exact development 7191/16128 (event 7184, fusion 7190), bit-identical reopen, byte-identical one-shot vs incremental model and credit, 19889 affected and 8134 untouched fibres. Native generation plan passed. Full 258048-transition discovery plan refused the old 262140 combined request limit. The operator's two corrections are upstreamed by equivalent source changes: recursive winning-feature ordinal no longer shadows the parent ternary digit, and the credit-batch CPU fixture evaluates the full program plus the local continuation's own program instead of assuming byte-identical plans.

Pinned core [cd0c49ee](https://github.com/chboishabba/dashiCORE/commit/cd0c49ee9525c36c304625e538adf03d20bc32c6) and this Leech descendant of [60af1141](https://github.com/chboishabba/LeechTransformer/commit/60af114171b8e0524766f8744058027122e69a5f) introduce dependency-closed resident shards. A shard may contain only complete decision dependency intervals; local score indices are rebased, and canonical global score/decision offsets are checked before device creation. Every shard retains the previous per-shard aggregate limits (262140 requests, 96 MiB binary payload, 400M visits, 64 pages), as well as the previous physical dispatch, workspace, fence and display policies. Logical ceilings are 4194240 requests, 12M recorded rows, 1.6B visits, 512 MiB paged binary payload, 512 pages and 128 shards. The native replay reader shares the expanded logical row bound. Actual GPU tables are placed in the canonical original score and decision suffix intervals, never merged as independent fitted models; no commit until the complete table passes native replay. Per-shard readbacks and workspace counts are recorded and checked.

Reference validation: local Python execution of the extracted new shard envelope validator and evaluator (matching source fingerprints), with stubbed inner packet admission, passed 4096 cut-oracle cases, 512 signed replay cases and 1536 malformed-envelope refusals. Committed Rust and full Python gate tests are written but not executed in the author environment. Full original corpus extent has not yet been measured under the new caps; an indivisible decision span, aggregate resource budget, timeout or native build may still refuse. Planner now logs extent counters and indivisible dependency intervals on failure. No claim of physical qualification, sustained throughput, cross-update persistent GPU state, or original GELU equivalence.

Run the same single entry point on the new pinned checkouts, using the original admitted prepared corpus, a fresh output directory, and the existing environment. Do not reuse a preflight receipt from the older locally modified checkout. No automatic GPU submission or relaxed hardware admission. The old successful host receipts and source identities should be preserved.


## Compact original-fibre reduction — supersedes cell-expanded candidate planning

Operator-reported second full-source attempt: core cd0c49ee, Leech 1cdb1666, host gate 33/33 and all native persist/reopen/continuation/generation-plan checks passed. Discovery stopped at 4,193,176 ordinary scores + 1,064 decisions (4,194,240 logical requests), 329,985 original rows, 4,147,244 decision references and 609,914,405 visits. These are prefix-at-refusal counts, not full-corpus totals. The obstruction is representation amplification: approximately one decision reference per score and only about 0.079 original rows per score.

Pinned core [d22eaa71](https://github.com/chboishabba/dashiCORE/commit/d22eaa71e17a5a68643990b99c848d5fb4617f06) replaces geometry feature-search cell expansion by exactly one original-row reduction summary per candidate feature plus one parent summary and one winner decision per eligible fibre. With d ternary digits, F=6(1+d)+d² features: 6(1+d)+d²+2 logical requests per eligible fibre before the selected all-data histogram, rather than one request per occupied fit/validation cell and a matching decision-reference row. The parent mode and fit hit count are independently reduced on the GPU; each feature returns its fit hits, validation hits and fallback parent-mode identity. Selection is unchanged: positive fit gain, strict validation improvement, first feature wins a tie. Native replay checks every compact summary and final winner; selected all-data histogram is still independently verified for checkpoint construction. Event leaf fitting likewise returns the three fitted modes directly from original weighted records, preserving missing/singleton refusal and lowest-target tie semantics.

Small fibres (up to 1024 distinct records) use a fixed 12 KiB shared-memory bitonic sparse-record sort. Large fibres use sorted original-row indices packed four per metadata row, not native histogram counts. Host validation checks permutation bounds, uniqueness/completeness, sorted key/target/index order and exact shared original source identity across all geometry candidates. Both referenced spans are independently rebased by the original bounded page planner. Each page additionally enforces 32M padded sort-work units, at most 8192 compact sort requests and 8M ordered original row visits. Previous logical, shard, physical allocation, per-dispatch, fence and device-admission ceilings remain unchanged. Full-source request inventory and maximum source span by request type are logged.

Local independent checks executed: 56 original geometry sources, 2765 feature summaries, 234 packed permutations and 702 malformed permutation refusals, 192 event-mode cases PASS; includes 65536 vocabulary boundary, missing addresses, 1024/1025 split, exact compare-exchange schedule and independent dictionary-count oracle. The local test used extracted projection/permutation and reduction reference functions, not actual Vulkan execution or the full repository gate. Additional Rust page-remapping and full packet/reference tests are integrated into the existing resident-decision gate. No Rust/GLSL/Agda compilation or actual full source plan execution in author environment.

The existing single x369_qualify_resident_candidate entry point pins the new core and now runs resident-discovery-capacity as the first integrated stage, before repeating already demonstrated persistence and continuation. All six integrated stages remain mandatory for acceptance; final identity rechecks the sealed plan. Run the original command on fresh pinned checkouts, fresh output and unchanged original admitted source. Do not reuse an old preflight receipt. Actual full-corpus counts and physical timing remain unmeasured; no guarantee against a remaining aggregate bound, build error or timeout. No GPU admission change, no new-source/sustained training or exact original GELU equivalence claim.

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

## 15 December — full native history discovery accepted (operator reported)

[Operator report](receipts/x369_nix_radv_weld_discovery_operator_20261215.json)
records PASS_DEVICE_HISTORY_DISCOVERY on the RX 580 using the existing
Nix RADV closure, same boot, after the pre-arm latch correction
[ff2974d](https://github.com/chboishabba/LeechTransformer/commit/ff2974de22f528de93c50f065c40cdebfb276da9).
The resident discovery child validates its source, plan, shader and runtime
identity before arming, and creates Vulkan handles only after arming.
The pre-arm case retains the previous complete attempt and has no new
armed attempt to consume. It is distinct from a killed armed child.
The operator's fix retains passive full-boot journal, cursor, PID, empty
KFD inventory and fresh KWin checks; the legacy marker cannot independently
prove the primary cause or a reaped exit. Missing display capture is
permitted for this pre-arm branch. This is scoped operational evidence,
not general supervisor-latch or hardware recovery authority.
The exact branch and fix are verified remotely; the raw incident
and GPU receipts remain local.

The six-stage integrated host candidate passed. Physical discovery
processed 498402 candidates in two shards and 57 pages, 1768807 weighted
rows, with full score parity and bit-identical reported model/credit/stdout.
57 submissions and fence waits, 236.86 ms summed submit-to-fence,
312.73 ms resident wall, 46.81 s end-to-end, zero reported kernel faults.
This is not new training or a sustained token throughput result.
The expensive host/verification path is now the dominant measured
budget; the difference cannot be assigned to any specific function
without phase timings. Do not repeat this discovery merely to obtain
the same acceptance. Preserve the real predecessor and consume its
verified outputs in the existing combined resident generation path.
General physical retirement remains false; no routine reboot.


## 15 December — actual device-discovery checkpoint to runnable language example

The next executable cut is **actual accepted GPU discovery output → original
tokenizer → resident recurrent autoregressive generation → independently
observed completion**. No repeated discovery, host-training substitution,
new PNF model, driver work, or modification of qualified checkpoints.
Original Leech-LILA: Anatolii Kornienko (DOI 10.5281/zenodo.18784424);
DASHI native categorical history weld and this acceptance bridge are extensions.

The fixed-source device discovery receipt is now admitted directly through
`--weld-discovery-prior` and `--weld-discovery-prior-sha256` in the existing
supervised runner. Retain the exact integrated host qualification as
the independent parity witness. Consume the actual discovery directory's
model and credit (not a host copy with the same name); verify model/credit,
development report, table, diagnostic, display, runtime and observer bytes.
Current same-boot lease must match the accepted predecessor, and the current
Leech checkout must descend from the observed discovery source. Use the same
admitted RADV driver bytes. The historical operator summary is not an admission
receipt. A changed lease or missing evidence refuses this direct path; no
automated recovery, reboot, retry, or manual latch changes.

`scripts/x369_weld_example.py` is a single example entry point with a CPU-only
registration phase and one separately reviewed supervised execution phase.
It reuses the accepted core d22eaa71, existing preflight and integrated handoff,
original chronological source and original tokenizer. If the isolated RADV
Python lacks SentencePiece, pass --tokenizer-python with an existing local
CPU Python that has it; the interpreter bytes are bound, and that subprocess
is used only for tokenization/decoding, not for GPU execution. Do not rebuild the accepted core
or rerun device discovery merely to register this example. All input digests
must be independently trusted; do not use the public summary as a substitute
for local receipt bytes. Fresh output directories only.

Illustrative future invocation, **not a request for an intermediate run**:
use the existing isolated Nix RADV interpreter and actual local paths.

    "$RADV_PYTHON" -m scripts.x369_weld_example prepare \
      --core "$CORE" --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
      --discovery "$DISCOVERY" --discovery-sha256 "$DISCOVERY_SHA" \
      --tokenizer "$TOKENIZER" --prompt "Once upon a time" \
      --gfx803-observer-root "$OBSERVER" --gfx803-observer-head "$OBSERVER_HEAD" \
      --display-icd "$ICD" --display-driver "$DRIVER" --display-driver-sha256 "$DRIVER_SHA" \
      --output "$EXAMPLE_PLAN"

Only after ordinary current operational review, the exact registered plan
and its reported digest can be consumed once:

    "$RADV_PYTHON" -m scripts.x369_weld_example execute \
      --plan "$EXAMPLE_PLAN/example-plan.json" --plan-sha256 "$PLAN_SHA" \
      --accept-residual-gpu-risk --output "$EXAMPLE_RUN"

The existing supervisor, child, native packet/oracle, queue/fence and
independent display/observer owners remain unchanged. Registration is not
GPU admission. Execute publishes actual generated IDs and original tokenizer
decoding, output/history parity, actual completion and distinct GPU fence,
resident-run wall and child end-to-end rates. The bounded example requires
all 128 requested tokens, no invalid readout stop, and >=900 actual emitted
tokens/s by the resident-run wall clock. No projected or input-token rate.
A valid operational parity receipt alone does not pass the example; slow or
incomplete generation produces REFUSE_BOUNDED_GENERATION_TARGET (exit 2)
with the diagnostic retained. Repeat counts and distinct tokens are diagnostic;
this is not proof of sustained language competency or production throughput.

Remaining P0: actual raw receipt reopening, native packet physical execution
and bounded generation quality/rate qualification; genuine device-owned
continued learning on disjoint original sources; original B64/tile16/parallel2
5/10/30-minute resident learner, exact checkpoint resume and sustained 900
target-token/s acceptance. The 128-step single-stream packed example cannot
substitute for that original learner. PNF/MP architectural experiments remain
on their separate research branch, not prerequisites of this runnable example.
No CI, new GPU execution or native build claimed by this source change.

CPU-only local testing: the exact new admission helper and test file were
materialized and verified against their Git blob hashes. All 7 new unittest
cases passed in isolation using the existing require/sha definitions; ancestor
lookup was mocked. The extracted optional CPU tokenizer subprocess was
compared against actual local SentencePiece on five toy prompt roundtrips,
with three identity refusals; all passed. No actual original corpus, full
supervisor suite, native compilation, current workstation lease or device
execution was checked in the author environment.


## 15 December — close the bounded device learning / generation continuation loop

Reuse the existing native `history-local-discovery-plan` and
`history-local-discovery-commit` Rust owners at d22eaa71. Do not replay
old chronological rows as new learning or replace the actual device result
with a CPU fit. Source admission now checks the exact disjoint append,
original group address allocation, new target-token count, retained asset
ledger, frozen development/heldout bytes, normalized window collisions and
canonical training identity independently at reopen.

The supervised device continuation must consume the actual accepted device
model/credit and independently observed predecessor receipt on the current
same-boot lease. The read-only generation return may intervene only if its
exact receipt and observation bind the same preceding device checkpoint and
credit. The isolated driver identity is retained. No unrelated GPU return,
automatic risk consent, reset or lease recovery is introduced.

The previously missing consumer of the extended device checkpoint is now
wired through the existing combined resident generation owner. The original
fixed-source host/device parity path is unchanged. An extension is admitted
by the exact parent/delta union and observed native result, not by requiring
the new model to equal the old model. The 128-token example entry point can
consume the updated checkpoint via the optional --extended-prepared,
--parent-prepared, --parent-device, --parent-device-sha256 arguments.

Use the existing x369_history_extension prepare owner with actual reviewed
new source windows (no acquisition or synthetic replacement by this change).
The new x369_weld_learning prepare/execute entry point accepts this exact
prepared extension, original preflight handoff, actual preceding device
checkpoint directory and its trusted receipt digest. Optional
--generation-prior and --generation-prior-sha256 bind an intervening observed
read-only generation return. CPU-only registration and supervised execution
remain separate. A future consolidated operator invocation can follow:

    "$RADV_PYTHON" -m scripts.x369_weld_learning prepare \
      --core "$CORE" --handoff "$HANDOFF" --handoff-sha256 "$HANDOFF_SHA" \
      --parent-prepared "$PARENT_PREPARED" --prepared "$EXTENDED_PREPARED" \
      --prepared-sha256 "$EXTENDED_SHA" --prior "$PRIOR_DEVICE" --prior-sha256 "$PRIOR_SHA" \
      --gfx803-observer-root "$OBSERVER" --gfx803-observer-head "$OBSERVER_HEAD" \
      --display-icd "$ICD" --display-driver "$DRIVER" --display-driver-sha256 "$DRIVER_SHA" \
      --output "$LEARNING_PLAN"

After ordinary current operational review, execute once with the trusted
plan digest and explicit existing risk consent:

    "$RADV_PYTHON" -m scripts.x369_weld_learning execute \
      --plan "$LEARNING_PLAN/learning-plan.json" --plan-sha256 "$PLAN_SHA" \
      --accept-residual-gpu-risk --output "$LEARNING_RUN"

The resulting device receipt and exact model/credit become the next parent.
Report actual new target tokens divided by child end-to-end seconds;
weighted score rows, replayed rows and kernel-only rates do not count.
Bounded rate acceptance is >=900 new targets/s. A slow but independently
observed, parity-valid delta is still acquired and must not be replayed as
new data. A rate refusal is distinct from operational failure.

Capacity is NOT closed: the original chronological wire limits cumulative
n*length to 2,000,000 token addresses, native counted credit limits mass to
2,000,000 transitions, and the device plan retains explicit work/packet
bounds. The 5/10/30-minute sequential original learner requires at least
270,000 / 540,000 / 1,620,000 new target tokens respectively at 900/s,
or 2,430,000 in aggregate (before any prior source). It cannot be certified
by this bounded cumulative carrier. Do not simply increase caps or count
weighted candidate rows. Original B64/tile16/parallel2 training is a separate
execution contract, not equivalent to this categorical weld.

Source implementation only; added regression cases for extended device
checkpoint identity and bounded rate accounting. Actual Rust/GLSL, full
supervisor, raw source/receipt, hardware and sustained qualification remain
unpaid. No CI and no change to the previously qualified checkpoints.

Local testing after the continuation weld: all ten receipt/admission/rate
unittest cases passed, including the direct learning predecessor, current
lease change refusal, read-only generation bridge, and five wrong-bridge
identity controls. The helper and test files were checked against exact
Git blob hashes 701643a53b1fd19433866a46aa00a5e9cc4dddf1 and
e0b28d71d0ce7e54afdc05e4a1b63382ee8421da. Tests used isolated fixture
artifacts, existing require/sha definitions, and mocked git ancestry;
no actual workstation device, observer, or full supervisor was exercised.


## 15 December — streamed native successor (source candidate)

Exact dashiCORE candidate: `8389ccdb499eae607f1218e4b62ab48b21da9f6b` on `research/x369-streamed-resident-20261215`. The previously qualified core and its receipts remain unchanged. The successor requires its own exact host preflight and independently reopens the prior native model on the frozen development receiver before migration. The existing supervisor remains the device and observation owner.

- The chronological archive permits up to eight million cumulative target observations. Canonical source union uses a streaming writer and disk-backed collision index; each new delta retains the original two-million-address bound. Host-only in-memory continuation retains its prior limit.
- Native counted credit scans and merges the canonical archive while retaining affected rows and exact marginal summaries. The old per-request, fibre, stratum, active work/cell, allocation and model limits still apply. Every accepted streamed commit must carry the actual native audit with exact retained plus delta mass and active extents.
- One resident Vulkan workspace is reused across dependency-closed discovery shards of one admitted transaction. Each first page replaces its initialized prefix, subsequent pages extend it only after retirement. All actual shard score tables are read back and replay-verified. No allocation reuse across separate acquisitions or leases is certified.
- Independent local Python fixtures checked 120 merge/projection cases, 360 malformed archive refusals, 1,029 shard boundary and stale-prefix cases, and exact chronological archive union of 2,465,190 targets with five duplicate/group refusals. These are not native compiled tests or device qualification. Native Rust and GLSL compilation remain unexecuted in the current environment.

The archive verification remains linear in retained source and may recur during admission; its wall cost and 75/90-second bounded execution limits are unmeasured on the actual corpus. The original B64 resident learner, exact charged 900 tok/s, 5/10/30-minute sequential profiles, cross-acquisition device retention, physical checkpoint-resume parity and coherent sustained generation remain open. The existing original B64 short resume probe is not a sustained profile. No CI, workstation run or qualified checkpoint mutation performed.


## 15 December — actual remaining readiness audit

Do not reconstruct the original B64 resident trainer or confuse its
acceptance with categorical learning. Leech PR 13 head
83bf607d088156c4fa9647945071407bda6be36c already owns original
B64/T63/tile16/parallel2 sustained profiles: d6e455abd registers
88/176/528 updates (end steps 96/184/536). They are independent replays
from step 8, not sequential checkpoint continuation. Existing paired
resume comparison is a separate owner. Last documented original failure
is a near-zero orientation mismatch (~1.19e-7), followed by selective
exact binary32 product-sign repair and source sealing. The candidate's
native/physical parity and charged 900 tok/s remain unqualified. Do not
infer the current lease from its historical blocked incident or bypass
the actual current operational admission.

The fixed-source 128-token example requires no streamed-core migration:
the qualified d22eaa71 core, original integrated handoff, actual raw
device discovery receipt, tokenizer and matching current observed lease
are the direct path. Actual full generation, quality and speed remain
unmeasured. No physical launch requested by this audit.

New normalized source-window index is a sorted canonical stream of
SHA-256 keys, including original train/development/heldout windows.
Initial extension bootstraps the disk-backed index from all exact old
bytes. Every new index is independently derived at admission; only an
exact previous accepted receipt that attests the parent's index allows
index reuse on the next acquisition. Legacy parents bootstrap instead.
Retained canonical archive bytes remain hashed and source groups checked;
the reuse eliminates repeated SQLite reconstruction, old per-window
hashing and token-level checks on unchanged source. It does not make
all admission cost sublinear. No GPU computation or new learner added.

Local tests: exact current discovery helper blob ce0985ee and existing
test blob e0b28d71 passed 10/10. Four archive test methods passed against
locally extracted index/archive functions with fixture dependencies;
test blob a068223c matches the local test. Controls include exact
bootstrap/reuse byte equality, reuse with SQLite connection forbidden,
14 duplicate/group refusals, three corrupt index refusals and three
changed source refusals. Integrated repository suite, native Rust and
GLSL compilation, actual source/lease and physical qualification remain
unpaid. No CI, no new workstation run, no checkpoint mutation.


## Read-only generation chain (initial runnable lane)

The exact qualified d22eaa71 source remains sufficient for the fixed-source
example, with its actual integrated handoff, actual observed discovery
checkpoint, tokenizer and current independently admitted lease. No
streamed core migration, original learner redesign, or replay of discovery
is needed merely to generate from that checkpoint.

After a successful independently observed read-only generation, the
original discovery lease is no longer current. Reuse the existing
generation-return bridge for a second prompt by adding
`--generation-prior /actual/previous-execution` and
`--generation-prior-sha256 <sha256 of its display-weld-generation-accepted.json>`
to x369_weld_example prepare. Keep the original discovery, integrated
handoff, tokenizer and learned checkpoint pins unchanged. Register a
fresh candidate for each new prompt, not a previously consumed plan.
The bridge validates the exact discovery receipt, model/credit, boot,
native output/history parity, loaded driver and independent observation.
Publication checks the registered predecessor lease rather than the
new lease created by the child. The latest generation return can also
authorize the existing genuine disjoint-source delta, but only through
its own registered candidate and source admission.

Do not use an unrelated GPU job, a stale receipt, or an unobserved output
as a predecessor. No retry, automatic recovery, reset or current-lease
override. Multiple successful prompts permit an actual frozen prompt
quality assay; they do not establish language coherence, original
B64 learning, or cross-acquisition allocation retention.

Local CPU receipt helper and test files were materialized and verified
against their exact Git blobs (48559d49 and 203cae08). Eleven unittest
methods passed, with mocked git ancestry and local lease/evidence
fixtures; includes two sequential read-only returns, exact post-child
publication, wrong registration/boot/lease, stale predecessor and
tampered evidence refusals. No full supervisor, actual workstation
receipt, GPU, native Rust or shader compilation run. The author
environment lacks cargo, rustc, glslc and spirv-val; no CI.


## 15 December — consolidated execution candidate

The original sequential branch is sealed at
331370bc915f5e986972f3d524551ac55d9712c9 (implementation
bfb58ebde8fb1d2c886a681246385b8c3788c2ec). Keep that checkout separate
from this categorical example checkout. It retains the original
B64/T63/tile16/parallel2 arithmetic and independent observed profile
gates. Its 8->96->272->800 schedule requires actual committed predecessor
bytes and the 900 charged target tok/s floor. No historical lease
override or GPU retry follows from source sealing.

Native chained candidate:
5c05f8e824cd34ba271d905a5847a1294a0fd4e5 on
research/x369-chained-resident-20261215 in dashiCORE. The earlier
qualified d22eaa71 and streamed 8389ccdb pins remain distinct. The new
host-only preview invokes the existing streamed counted-credit owner,
returns a sealed packet and predicted model/credit/report, and never
substitutes a reference table for device readback. Two consecutive
genuine source extensions can be registered using the existing
x369_weld_learning prepare arguments plus --next-prepared and
--next-prepared-sha256, with the exact new core host preflight receipt.
Both source unions and actual appended asset identities are checked;
the maximum of the two validated physical workspace extents is allocated
once. Actual GPU table 1 must pass the native receiver and match the
sealed checkpoint before packet 2 uses the same workspace. Actual table 2
is independently replayed. The original supervisor observes the entire
bounded transaction, uses the original one-second fence limit and
360-second whole-child limit; each native stage retains its own timeout.
Intermediate receipts are historical only; only the terminal acquisition
can authorize new GPU work. Failure does not authorize retry or a CPU
fallback. Chain-result.json reports actual new targets and registration
plus child wall time, not weighted scores or original B64 throughput.
These two deltas do not establish unlimited streaming or fully GPU-owned
fitting/selection.

Local exact extracted shard function (blob fc2d5afa) and test module
(blob 50fc0832) passed 3/3 methods: one workspace across two acquisitions,
separate canonical score/decision suffixes, four physical-counter
refusals and an aggregate coverage refusal. These are mocked device
results, not an actual native build, complete supervisor test or GPU
qualification. The new test module is registered in the existing display
host gate. The author environment lacks cargo, rustc, glslc and
spirv-val; distribution host DNS unavailable. No CI.

A single local dispatcher now delegates to the existing owners:
```sh
python -m scripts.x369_train_run_handoff audit --core /actual/chained-core --original-root /actual/sealed-original
python -m scripts.x369_train_run_handoff build --core /actual/chained-core --output /fresh/native-preflight
```
Audit verifies exact clean checkouts and the original source seal, and
reports missing tools or exact optional --preflight/--preflight-sha256
receipt. Build runs the existing host-only forward gate, not a new GPU
owner. Once the relevant original/categorical plan has been prepared
and independently reviewed against the live lease, execute only that
exact plan using the same dispatcher:
```sh
python -m scripts.x369_train_run_handoff execute --lane generation --plan /actual/example-plan.json --plan-sha256 ACTUAL_HASH --output /fresh/generation --accept-residual-gpu-risk
```
Use lane learning with the actual learning-plan.json, or lane original
with its plan.json and --output equal to its prepared directory plus
--original-root, --gfx803-root, --local-output. Each operation remains
one-shot with the existing supervision and exact evidence gates; no
automatic advancement or plan reuse. The original learner's source
seal is fixed but compiled/physical numerical qualification remains
unpaid. The two-acquisition candidate is source-implemented and locally
reference tested only. Actual native build, integrated supervisor
qualification, physical parity, 900 tok/s and coherent 128-token
generation are still pending. No intermediate workstation run requested.


## 15 December — TRAIN throughput candidate, not physical acceptance

The operator qualified eff329e8 / c920c66: 4096 generated tokens,
zero reported GPU faults, two actual acquisitions in one workspace,
2016 new targets in 171.01 charged seconds (11.79 tok/s).
The 900 tok/s TRAIN floor failed. Generation reached 1036.75 tok/s
end-to-end on the final checkpoint; baseline generation used a different
initial corpus, so diversity change is not an isolated learning effect.

Candidate core a8e0161d77382e80826a1a244cbb80eb80c40507 (research/x369-train-hot-fibre-20261215).
Retain the original eff329e8 and c920c66 branches and all actual
checkpoints. The new candidate must compile and pass the same native
host gate, including exact native transcript equality and seven
negative controls. It uses the actual vocabulary chart's canonical
logical work factor (1408 for vocab 2048, versus uniform 4096),
without increasing the 1B/10M limits or physical shader bounds.
Sparse held-out feature credit computes modes once per bucket,
and sort keys are computed once. This does not yet retain complete
per-feature histograms across acquisitions.

The chained registration computes the first packet once, then the
second packet once. It stores separate native expected score/decision
transcripts, native preview models, canonical credit, and source/audit
identities. The shader sees only the original packet. Each actual
device table is compared in full by the native verifier before the
sealed native model/credit is published; a changed byte, wrong extent,
or changed source refuses publication. Full historical native replay
remains available in the single-acquisition owner. This is a verified
host-planned commit, not autonomous GPU-only learning. No oracle values
are supplied to device scoring. D2H full-table transfer remains.
Timing receipts separate registration, native previews, device
acquisition and native verification/publication.

The candidate launches one bounded privileged KWin counter reader
per supervised run, not one sudo process per poll. It still checks
KWin UID, executable, generation, BDF and counter continuity, and
retains the existing independent host collector and journal checks.
Install the new reviewed helper at a SEPARATE root-owned path so the
previous qualified branch remains usable:
```sh
sudo install -o root -g root -m 0755 scripts/x369_kwin_fdinfo_helper.py /usr/local/libexec/x369-kwin-fdinfo-session-v1
```
No global ptrace-policy change, no broad sudo rule, no root GPU
execution. This installation is a deliberate operator operation,
not performed by the author. No GPU execution requested until host
qualification and review of the combined candidate. No CI.

Local independent Python weighted-score equivalence: 180 randomized
cases; chart-envelope check over vocabularies 2..65536; fixed read-only
pipe two-response and invalid-command controls passed. Native compilation,
full Python integration and real helper/sudo behavior are unpaid here.
The underlying TRAIN throughput, persistent hot-fibre sufficient
statistics, autonomous GPU selection and language quality are open.


## Persistent hot-fibre credit successor

Core a2133f7a35a40820ab1f87cd4e90913576ce418b. A separate bounded X369FEATURE1 archive retains exact
fit and validation target histograms for candidate features in each of
the three history consumers, keyed by original pair and feature code.
An authenticated prior sidecar is reopened at the original checkpoint
identity; existing histogram cells receive only newly acquired group
rows. Missing/capacity-evicted entries rebuild from the complete
affected evidence. Touched entries not visited are discarded.
Unchanged entries retain exact credit. Native marginal and signed
score guards and complete actual GPU table verification remain.
Cache capacity is at most 250000 logical cells, dynamically reserved
from available headroom within the existing 10M-cell budget. An old
larger archive is validated in full but only fitting entries allocated. The GPU packet and X369WELD3/X369ECREDIT1
canonical formats are unchanged. The cache is published only after
actual table parity and bound in the terminal receipt; a historical
checkpoint without a cache uses cold acquisition. A corrupt admitted
sidecar is refused, not silently replaced.

This is persistent history feature credit, not a persistent full
event confirmation/recursive bank cache or device-owned adaptive
selection. Original raw rows are still reopened for the shader and
full-table D2H remains. Native tests exercise two-acquisition exact
histogram continuation, cold/cached equivalence, stale/identity/tail
refusals and model/packet/transcript parity. The new source must pass
the existing host gate before physical use. No actual throughput
improvement claimed.


Independent local mathematical reference test (Python, not the
compiled Rust implementation): 120 randomized scenarios over vocabulary
charts 27, 81 and 2048, the three original history consumer role
partitions and two successive disjoint acquisitions; 42,240 exact
feature-score comparisons passed against row-wise recomputation.
In this synthetic assay the incremental method projects 802,560 new
rows across feature/role calls instead of reprojecting an additional
5,808,000 old rows. These are logical projection counts, NOT elapsed
runtime or actual corpus performance. Native tests include a complete
two-acquisition cached-vs-cold packet, transcript and model comparison,
a nonzero cache-hit requirement, and final original-source equality.
They remain unexecuted in the author environment (no Rust toolchain).


## Recursive event credit and device-fitted signed proposals

Core ddf61c3593293406c3b49fcdba5efd64891d3834 (research/x369-train-hot-fibre-20261215). The bounded
X369FEATURE1 archive extends its exact key namespace to root and
conditioned recursive event fit, discovery and independent asset-group
confirmation. Original fit/discovery/confirm roles and root/leaf identities
are retained. Discovery and confirmation retain (suffix baseline,target)
pairs; they may reuse prior counts only when old suffix predictions on
all original retained discovery/confirmation rows agree with the current
fit shadow. A changed baseline rebuilds those entries. The fit projection
is baseline-independent; recursive confirmation scores both the suffix
and frozen root against the same underlying group counts. Unvisited
changed-fibre entries are discarded. The existing cache cap and all
original role, group-support, strict-gain and tie rules remain. Receipts
carry per-family hits/misses, reused rows and suffix-rebase counts.

Native proposal requests 16/17 now carry fit and discovery original
weighted rows in one packed span, with the actual suffix/root baseline
only on the discovery rows. The existing integer shader fits the three
candidate modes from the fit partition and consumes those actual modes
in the same workgroup for the signed discovery score. No host predicted
leaf target is a proposal operand. Small and large sorted-span variants
retain existing bounds, with explicit extra pass accounting. The existing
mode audit request remains; actual winner and confirmation outputs still
undergo full score-table parity. The CPU still determines root/child and
confirmation query dependencies. This is not full device-owned adaptive
acquisition and does not claim GPU-side persistence of the histograms.
The extra fused fit may increase device work; no performance claim.

Local independent Python reference (exact Git blob 6376af227674ff337075e955699bdd7db1e7965e)
passed 6000 fit, 12000 signed, 28092 per-group confirmation, 12000 fused
proposal and 6000 suffix-rebase comparisons. It models weighted original
rows, four vocabulary charts, root branches and changed baseline. The
registered host gate also runs actual proposal packet admission controls,
including host leaf operand, missing/illegal baseline and malformed
permutation refusals. Native tests include cache round-trip and rebase,
nonzero event cache reuse, complete original native model/packet/transcript
parity, and independent raw-row reference parity. Those native and GLSL
tests are unexecuted here. No GPU execution, CI, lease changes or checkpoint
mutation. Existing qualified eff329e8/c920c66 remains available. Full
raw-row reopening, device-resident delta statistics, adaptive next-query
ownership, full score table D2H elimination, TRAIN rate and quality remain
open. Do not label the candidate physically qualified.


## SLR-style reverse credit index successor

Core 8899edcd76b53391da1d4935cc325a2b9b5003af. The streamed credit now
persists X369CINDEX1 beside the canonical X369ECREDIT1 archive. Following
SLR SharedIncidence / checked reverse-posting ownership, it binds exact
three-role additive HistoryMarginal state and a canonical fibre -> distinct
row interval posting. On the first migration from an older checkpoint the
legacy full semantic scan is retained; the produced successor writes the
index in the same canonical merge pass. Every later acquisition reopens only
old rows in delta-touched fibres plus the authenticated additive marginals.
The complete raw credit remains an immutable canonical evidence archive and
is byte-copied into its canonical sorted successor, but it is no longer
semantically rescanned to reconstruct all old marginals/fibres/groups.
The native audit reports indexed=true/false and retained vs touched distinct
rows. The index is checkpoint-bound in the observed receipt; corruption or
credit/header mismatch refuses. This reuses the SLR reverse-posting pattern,
not a new semantic policy. It remains host/disk resident; GPU-resident
histogram mutation and actual-root-driven recursive program construction are
separate ownership cuts.


## 15/30/60-minute categorical TRAIN campaign

LeechTransformer provides x369_tinystories_duration_source and
x369_weld_duration_campaign. Source acquisition is restricted to the official
TinyStoriesV2-GPT4 TRAIN file SHA256
6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443.
The earlier TinyStories V2 GPT-4 validation file is not eligible for new
training. The source builder streams marker-delimited whole stories, creates
new reviewed train-only asset groups, selects globally unique non-overlapping
64-token windows, preserves frozen base development/heldout, and prepares
sequential history extensions through the existing union owner. By default it
fills the largest even number of 4096-window acquisition batches that fit the
existing 8M transition archive policy. The campaign runner consumes pairs in
one resident workspace, never retries/relabels a delta, stops on any <900
tok/s pair, and records immutable 15/30/60-minute charged-time milestones.
At 900 tok/s the cumulative targets are 810000, 1620000 and 3240000 new
target transitions, requiring 12858, 25715 and 51429 64-token windows.


## Duration archive quota

The streamed chronological evidence archive quota is 16,000,000
transitions for the duration candidate. This is a disk/evidence policy only.
The original 2,000,000-address per-delta source bound, 1,000,000,000 active
work bound, shader dispatch/page limits and GPU workspace limits are unchanged.
With 2,048×64-token disjoint batches this permits roughly 120 paired batches
from the current ~260k-transition TinyStories checkpoint, i.e. about 15.48M
new transitions: enough for a 60-minute campaign up to about 4.3k charged
target tok/s before source-archive exhaustion. The 2.23GB TinyStories train
source is much larger than this admitted subset.

The default delta is 2,048 windows (129,024 target transitions). At vocab
2,048 the chart work factor is 1,408; this leaves materially more headroom
under the unchanged 1B active-work cap on hot fibres than a 4,096-window
delta. The source builder permits an explicit smaller even campaign but does
not automatically retry/re-tokenize after a refusal.
