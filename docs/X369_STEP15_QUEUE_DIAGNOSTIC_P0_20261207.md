# Step-15 changed-topology diagnostic P0 (7 December)
Original checkpoint: ca603439528ed5137b2506f9df64f6e3e27b5080, SHA256 88e74c7ffd4cce3e9f1c40ac678fc123fc574cd90969b848137b9d09abbf1e52. Original backend 6a47eb1b; new diagnostic core 32656cb5519c2e017fd28e9bf5e06a8ca159690e on fix/x369-pinned-queue-diagnostic-20261207. Do not rebind original spec or checkpoint. Original Leech-LILA Anatolii Kornienko, DASHI C3 port.
Implemented: explicit optional queue_diagnostic in resident_ar_consumer_cut_v2 policy (graphics_compute_required, finite fence_timeout_ns 0.5–2 s, B64/T16/parallel2), eight exact descriptor extents and uint32 bound, device shared-memory/workgroup limits, durable pre-submit segment manifest (mapped RADV SHA, stage identities, push bytes, descriptor shapes, group and layer). Requires existing local X369_DISPATCH_PLAN_DIR and X369_RADV_SHA256 (accepted 0580ed99c59877b82218f842bbbc3625ee5e3b1230d0290176b016cc51bb445b); X369_STAGE_TRACE=1 for live correlation. No math/shader edit.
**Blocked:** new policy is for separately registered diagnostic spec, not authorization to resume original step8. Existing source/spec identity checks are intentionally unchanged. Need explicit checkpoint transition authority with immutable source and spec/checkpoint digest, complete six-field equivalence, exact route/sign parity, independent operational admission, and sustained >=900 tok/s. Gate F CLI integration and independent devcoredump capture qualification remain open. No GPU workload authorized. CPU tests: python -m unittest tests.test_x369_parallel2_contract; new core queue tests separately. Prior bounded receipt remains valid.

## Host-only admission entrypoint and executed isolated tests
Gate F prepare now accepts --queue-diagnostic with explicit --batch 64 --select-execution --spv-tile 16 --spv-port-mode parallel2 and the pinned diagnostic core. Start with --host-only in a **new** output path. This CLI only prepares a fresh registered diagnostic; it does not alter or extend ca603439. Source gate includes parallel2 contract tests. Do not invoke non-host-only preparation until new operational admission, independent watcher ready, and explicit one-shot risk decision. Exact copied Git blobs 78c81fbeeebe83890f1e13c64696c7e4e4b8fb96 and 30f6204e5aae80d8bb9151bcd699980e0e786f1b passed both unittest methods in isolated local CPU execution. gfx803 bounded watcher two fixture methods also passed, copied exact blobs a17b01db2bb267d4663bc373e074f9b637bbaa6d and 0f043f960aba7359c1227317aeec682bc02ae110 (gfx803 commit 739e3d78). No full host test or GPU call. The continuation guards in x369_geometric_p0.py and x369_geometric_campaign.py explicitly reject changed SPIR-V and source; do not relax them. Exact bounded source-bound checkpoint transition and physical qualification remain open. Existing Gate F registered-update preflight requires start==0, so simply changing extend arguments cannot qualify step8.

## Step-8 transition implementation and operator handoff
The exact original state is now admitted only by a separate sealed transition lane, not a general continuation exemption. Code commit 8e729c40f41c515c6218e215f30e3fda338b073e, base 1e1b2186; executable-source seal is in docs/receipts/x369_step8_queue_transition_source.json. Existing continuation comparisons remain in force for all other campaigns. The only accepted diagnostic parent is the original ca603439 step8, checkpoint SHA256 88e74c7ffd4cce3e9f1c40ac678fc123fc574cd90969b848137b9d09abbf1e52 and original model digest 78ddd16b889b94ec09c42fa8a96df625d586d4b286efd90fd4dc28abc3281f73. All original spec fields compared except the explicit backend, absolute bounded schedule, checkpoint/registration, paths to byte-identical inputs, and retention policy (retain all three diagnostic outputs). Original source registry and complete parent chain verified in the old checkout. The new executable source inventory is checked, the immutable backend pin is required, and the normal learner still restores original model, RNG, sampler cursor and optimizer payload, and checks exact registered runtime, learning operation and trainable inventory.

### Local CPU tests before any GPU attempt
```sh
python -m unittest discover -s tests -p 'test_x369_queue_transition.py' -v
python -m unittest discover -s tests -p 'test_x369_parallel2_contract.py' -v
```
The exact copied guard and test blobs 940fcb805e8c2832a44d592344edf613be2c4665 and 17bd0e5a580a33fecdd5dfa400c0617aa0c08935 passed 4/4 isolated CPU unittest methods. They cover both variant schedules and refusal of changed settings, geometry, backend pin, parent cursor, corpus hash, and changed learning source. Full host integration and physical GPU acceptance have not been run. Run the pinned core CPU tests and shader admission on the host before the explicit run. No CI or hardware work performed here.

### Prepare (no GPU children)
From clean sealed LILA checkout (use the source-seal commit), with exact old ca603439 checkout and diagnostic DASHICORE 32656cb5 checkout, use the previously admitted Python environment:
```sh
python -m scripts.run_x369_step8_queue_transition prepare \\
  --spec "$ORIGINAL_GATE_F_ROOT/spv_adaptive.json" \\
  --parent-run "$ORIGINAL_GATE_F_ROOT/spv_adaptive/ar_adaptive_unified" \\
  --old-checkout "$ORIGINAL_LILA_CHECKOUT" \\
  --core-root "$DIAGNOSTIC_CORE_CHECKOUT" \\
  --output "$NEW_DIAGNOSTIC_OUTPUT"
```
Choose a fresh output path whose parent exists and has adequate disk space; never point at original run. Prepare checks the original registration, source and exact chain in the original checkout. It writes both immutable specs and plan.json, without authorizing GPU work. Original checkpoint bytes and registration stay untouched.

### Explicit one-shot run (only after CPU preparation and independent operational admission)
Use the original isolated RADV 26.2.5 environment from the successful Gate F, normal KDE, no RADV_QUEUE_DISABLE override, and the independently admitted new boot lease. Choose an existing local observer directory (not network storage). Check the passive dump reader is permitted on the host. Use gfx803 checkout containing 739e3d78 and 0d320de3; no recovery patches deployed.
```sh
set -o pipefail
python -m scripts.run_x369_step8_queue_transition run \\
  --output "$NEW_DIAGNOSTIC_OUTPUT" \\
  --gfx803-root "$GFX803_CHECKOUT" \\
  --local-output "$LOCAL_CAPTURE_DIR" \\
  --accept-residual-gpu-risk 2>&1 | tee "$LOCAL_CAPTURE_DIR/step8-queue-diagnostic.log"
```
The controller requires an existing admitted distinct boot, arms independent host observation and dump capture, and launches no more than five separately supervised <=90s GPU children: step8 whole-model parity, step8 local parity, uninterrupted step8->16, split step8->12, split step12->16. Every child retains B64/T16/parallel2, strict graphics-compute family and unchanged learning guards. Both variants retain the original >=900 tok/s floor (including each split chunk). No automatic retry or queue fallback. Failure leaves an immutable run-start marker and diagnostic evidence; stop and inspect. During failure the independent watcher may remain active for its bounded capture session; do not terminate it mid-dump. Success requires 6/6 exact payload fields, exact learning decisions, original eight-step trace prefix and measured throughput, and complete passive observation. Result remains diagnostic, not automatic production promotion or physical recovery certification. Original step8 is still the production checkpoint. No automatic continuation to 32/64/256.

Remaining physical limitations: actual host toolchain and checkpoint bytes unavailable here; exact queue choice, native numerical parity, sustained throughput and sysfs permissions must be paid by the operator. Fence timeout/quarantine does not cancel GPU work. The forward dispatch manifest is not yet exhaustive for ancillary dynamically recorded programs; keep existing tracing and independent dump capture. A graphics-capable family does not establish that the original hardware failure is solved.
