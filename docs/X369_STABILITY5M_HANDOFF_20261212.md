# Five-minute resident stability qualification — 12 December 2026

Operator explicitly permits a longer local workload; the assistant's 90-second development bound is not the operator's GPU lifetime requirement. Fixed 88 consecutive original B64/T63/tile16 updates, cursor 8→96, 354816 target tokens. At the reported 16-update resident duration 56.276 s, modeled active learning duration 309.518 s (including source acceptance and diagnostic logging, excluding charged setup/close). Not a five-minute GPU-kernel-only timer or guaranteed duration. Single terminal checkpoint boundary using existing original publication and reopen owners. No intermediate payloads, no change to 900 charged floor, no checkpoint on refusal, no promotion or split parity claim. Original source, core, isolated process ownership and numerical guards unchanged.

The extended wait is exactly 420 s for the exact five-minute uninterrupted phase, not a generic timeout override. Preflight waits remain 90 s. Existing per-segment submission budgets and IPC bounds, independent observer, journal gap checks, whole-process group retirement and independent durable fault latch unchanged. Passive observer must admit the actual 420-second wait inside its existing 900-second session. No automatic retries or known-fault replay. No hardware recovery or deployment claims.

Admission: exact prior 16-update plan 05f8f5e52688ea73d2c7c6cb32aff50004b074b0212e2c14d89c0cf45fc6f779 and current complete observed performance-refusal lease; actual prior result, native/returned/observed artifacts and lifetime receipt must agree. Prior full supervisor call interval is read from retained lifetime receipt. Modeled active duration 280–340 s and modeled group interval <=380 s are screening criteria, not physical guarantees. New before/after group VRAM/GTT, per-step memory, full native submission and observer evidence retained. Stop after first failure; if anything mismatches do not change the lease or reuse an old output directory.

## Operator handoff

Use same Nix Python environment as last run, existing clean original ca603439 checkout and separate new worktree. CPU prepare first:

    export HSA_OVERRIDE_GFX_VERSION=8.0.3
    export ROC_ENABLE_PRE_VEGA=1
    export VK_ICD_FILENAMES=/var/tmp/radv_26_2_5_isolated/radeon_icd_26_2_5.json
    BASE=/mnt/truenas/comet-net/experiments/x369_native_translation_20261126
    PRIOR="$BASE/step8_stability16_boot84a41ff2"
    NEW="$BASE/step8_stability5m_boot84a41ff2"
    python docs/tools/prepare_x369_stability5m.py --prior "$PRIOR" --old-checkout "$ORIGINAL_CHECKOUT" --output "$NEW"

New integrated CPU regression tests are written but not yet run by author. Only if CPU readiness passes, original current complete lease matches and operator accepts residual GPU risk, execute once in the same environment:

    python -m scripts.x369_device_lease check-cold-boot &&
    python -m scripts.run_x369_step8_persistent run --output "$NEW" --gfx803-root /mnt/truenas/comet-net/gfx803_compat_graph --local-output /var/tmp --accept-residual-gpu-risk

No reboot or driver install requested. Retain result, full group lifetime receipts, native/observed receipts and terminal checkpoint/receipt if admitted; preserve old step8 and existing evidence. Report desktop responsiveness separately. This is operational stability qualification on existing stack, not candidate deployment.
