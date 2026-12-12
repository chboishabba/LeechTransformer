# Fixed sixteen-update stability qualification — 12 December 2026

Successor to PR10, not a change to prior one-shot evidence. Original step8 checkpoint to step24 (16 updates, 64,512 tokens), B64/T63/tile16/parallel2, same graphics+compute policy and separate HIP/Vulkan owners, same core 2fce981d, original numerical checks and 900 charged floor. No checkpoint on a performance refusal, no production promotion or split parity claim. No increased timeout: 90 s child wait remains. Only the exact complete, clean performance-refusal predecessor at plan bfff56d18240f9ace388fa88af0ad7a4d2faa0e1b8738caabda77152118a5daa is accepted. Reopen actual prior result, observed/returned/native receipts, lease and boot evidence and validate the original performance refusal. No recovery, lease mutation or automatic retry. A different live predecessor is a blocker.

Prior operator evidence: 64.833 s arm-to-observed-exit, 58.385 s charged, about 41.768 s resident, projection for four additional updates about 13.923 s. Modeled 78.756 s arm-to-observed-exit, leaving 11.244 s to the nominal wait limit. Pre-arm initialization and variable operation cost are NOT measured in this projection; it is not a guaranteed margin. Require modeled interval <=80 s as a conservative screening threshold, not physical proof. Actual new group timing is measured around the existing supervision call (includes observation); pre/post group board-wide VRAM/GTT recorded through read-only sysfs, alongside existing per-update samples and detailed native submission receipts. Missing memory sample stays null. No added GPU commands. Do not infer physical retirement or indefinite leak freedom from these counters.

Step16 prior: tok_emb.weight, 3 native evaluations / 339 segments, 4.379 native s, 1.836 source guard s, 6.217 total. Additional work accounts for much of the spike, but no actual max fence latency was supplied. Inspect retained native receipt and per-segment trace; no claim of absent fence deterioration.

## CPU-first handoff

From a clean detached checkout of this branch, same previously working Nix staged-venv/torch-site/Vulkan environment and original ca603439 checkout:

    export HSA_OVERRIDE_GFX_VERSION=8.0.3
    export ROC_ENABLE_PRE_VEGA=1
    export VK_ICD_FILENAMES=/var/tmp/radv_26_2_5_isolated/radeon_icd_26_2_5.json
    BASE=/mnt/truenas/comet-net/experiments/x369_native_translation_20261126
    PRIOR="$BASE/step8_stability12_boot84a41ff2"
    NEW="$BASE/step8_stability16_boot84a41ff2"
    python docs/tools/prepare_x369_stability16.py --prior "$PRIOR" --old-checkout "$ORIGINAL_CHECKOUT" --output "$NEW"

The helper retrieves original paths from the hash-bound PR10 plan and runs CPU prepare only. New fixed-scope, prior timing and terminal return tests are committed, not yet executed here. Integrated readiness (all existing and new CPU tests, shader/core admission, live predecessor and timing projection) must pass before any GPU run. Report plan hash and projection from plan.predecessor.operational.timing_projection, plus prior native fence evidence. Preserve all old artifacts. No GPU run authorized by this handoff. Subsequent physical test requires separate review and explicit residual-risk consent; stop at first refusal, no retry or deadline increase.

Existing checkpoint owners and prior physical parity retained; no new checkpoint system, no relaxed production threshold. Native driver deployment remains a separate package.
