# Fixed twelve-update stability qualification — 12 December 2026

Scope: original Gate F step 8 (checkpoint SHA256 88e74c7ffd4cce3e9f1c40ac678fc123fc574cd90969b848137b9d09abbf1e52) to step 20, no new model or learning rule. B64/T63, tile16, parallel2, gfx+compute queue, isolated HIP/native owners and DASHICORE 2fce981d unchanged. The separate stability plan schema admits exactly one 12-update group after the original two numerical preflights. Existing 90-second group supervision, one-shot output, passive observer, journal-gap checks, native fence/cache/return and source identity checks remain. The 900 tok/s charged floor is unchanged; a clean performance refusal may record stability_execution_passed=true and performance_passed=false without publishing a checkpoint. It still exits nonzero. No split parity claim, release, recovery or production promotion.

Predecessor: only the exact previous plan 9702e66ffb81ff385029dd69da242c9aa8f470fec984440783ac12170e7d681a (be88b5dd), current complete lease, original cold boot evidence, exact observed state/lease/return bindings and actual performance refusal verification. No same-boot recovery or lease clearance. Any changed lease, missing proof, fault, timeout or other refusal stops. The original PR9 branch remains unchanged.

## CPU preparation only

Use the same Nix staged-venv + torch-site + Vulkan environment as task-10100, including isolated ICD and the original registered ROCm flags. Use a clean detached checkout of the sealed stability revision. ORIGINAL_CHECKOUT is the existing clean ca603439528ed5137b2506f9df64f6e3e27b5080 checkout used for the previous preparation.

    export HSA_OVERRIDE_GFX_VERSION=8.0.3
    export ROC_ENABLE_PRE_VEGA=1
    export VK_ICD_FILENAMES=/var/tmp/radv_26_2_5_isolated/radeon_icd_26_2_5.json
    BASE=/mnt/truenas/comet-net/experiments/x369_native_translation_20261126
    PRIOR="$BASE/step8_persistent_be88b5dd_2fce981d_boot84a41ff2"
    NEW="$BASE/step8_stability12_boot84a41ff2"
    python docs/tools/prepare_x369_stability12.py --prior "$PRIOR" --old-checkout "$ORIGINAL_CHECKOUT" --output "$NEW"

The helper derives the exact original spec, parent run, pinned core path and historical fenced/score/evidence paths from the hash-bound retained plan, then invokes only CPU prepare. Preserve all old paths. The integrated source gate now includes new fixed-scope, exact predecessor and step20 performance-return fixture tests; operator must confirm all modules and shader/core readiness pass. The entire source inventory and test bytes are sealed. No actual GPU or full integrated CPU qualification has been performed by the author. Local extracted phase/predecessor fixtures passed 10 controls using a mock lease; this is not the actual gate.

## GPU run (only following reviewed CPU readiness)

    python -m scripts.x369_device_lease check-cold-boot
    python -m scripts.run_x369_step8_persistent run --output "$NEW" --gfx803-root /mnt/truenas/comet-net/gfx803_compat_graph --local-output /var/tmp --accept-residual-gpu-risk

The run command itself rechecks the parent registration environment/kernel before any supervised child. It requires explicit operator residual-risk consent. No retry, deadline increase, lease edit, driver deployment or power cycle requested. Stop after first error. The expected charged learning-group duration is about 60.15 s extrapolated from eight updates, not a wall-time guarantee; host work can cause the unchanged 90 s limit to be reached. Do not raise it merely to obtain a pass.

Memory: record per-step board-wide VRAM/GTT used/total through read-only sysfs after existing HIP fence and before final teardown; unavailable samples are null. Existing HIP allocation/reservation telemetry, native evaluation/segment spans and submission latency receipt remain. Detailed traces enabled. Inspect per-step trend and display responsiveness separately; no display responsiveness proof from a zero-fault log. No acceptance threshold for a leak is invented. Preserve full logs, result, observed/returned/native/refusal receipts, memory traces and any fault artifacts. Compare learning-phase vs charged throughput independently. Keep original step8 and all existing live dependencies; do not retire old payloads under this diagnostic's full retention contract.
