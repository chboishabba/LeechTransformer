# Step8 queue initialization isolation — 7 December 2026

## Observed incident (operator report; raw capture not yet ingested)

LILA 7dd9cbf2, core 32656cb5, isolated RADV 26.2.5-arch3.1, boot prefix 2708a364. CPU tests, immutable original step8 prepare, and new-boot admission passed. Child 139625 spv_model: model upload 0.35 s, entered vulkan.source_admission at 23:53:11.516, deadline at 23:54:27.470, SIGKILL. No dispatch-plan receipt or recorded Vulkan compute submission; zero observed kernel faults and no devcoredump. This is an initialization timeout, not proof of a compute-ring fault or clean retirement. Lease blocked; supervisor fault retained. Original checkpoint remains immutable. Request operator commit raw stage tail, supervision and kernel receipts, observer samples and actual boot UUID. Do not include checkpoint payloads or private environment values.

## Implemented
- Dedicated branch based on sealed 7dd9cbf2 (not newer spectral changes on LILA PR #5). Exact new implementation fad14397e4f2155073e698a83c6c09a108be78c3, core bfb15a466bc3a8825d5eaa2fbb5112b6b46b2fda (DASHICORE PR #6).
- Fine-grained flushed host markers around core import, stream/device creation, queue selection, HIP-backed bank packing, buffer allocations, shader compiler, pipeline creation, descriptor and command recording, /proc/self/maps, driver hash, serialization, fsync and teardown. Trace adds no GPU query or fence of its own.
- One source-bound step8 setup-only child, preserving B64/T16/parallel2 and strict graphics_compute_required, no Vulkan submissions or learning. ResidentStream rejects Program.run before any driver call; ResidentAR stops before init_program.run. Existing HIP startup/model upload and weight packing still occur. Setup-only does not mean CPU-only or absence of driver interactions.
- Existing 90s supervisor, lease, independent capture and observer unchanged. Incident boot prefixes excluded; no same-boot retry or automatic clearing. No fresh GPU launch until independent new-boot operational admission.
- Original checkpoint, source and input identity unchanged; separate seal and fresh diagnostic output. No production checkpoint promotion.

## Host CPU checks before any device access
From exact sealed LILA setup branch:
```sh
python -m unittest discover -s tests -p 'test_x369_queue_transition.py' -v
python -m unittest discover -s tests -p 'test_x369_parallel2_contract.py' -v
python -m unittest discover -s tests -p 'test_x369_spv_model.py' -v
```
From exact core bfb15a466bc3a8825d5eaa2fbb5112b6b46b2fda:
```sh
python -m unittest discover -s tests -p 'test_x369_queue_diagnostic.py' -v
python -m unittest discover -s tests -p 'test_x369_setup_trace.py' -v
```
Run existing shader admission as well. These new full host tests and actual native initialization are not executed by the implementation worker.

## CPU preparation
Use the previous original spec, parent run and original ca603439 checkout, but new exact core and sealed LILA setup branch; choose fresh output separate from failed attempt.
```sh
python -m scripts.run_x369_step8_queue_transition prepare \
  --spec "$ORIGINAL_GATE_F_ROOT/spv_adaptive.json" \
  --parent-run "$ORIGINAL_GATE_F_ROOT/spv_adaptive/ar_adaptive_unified" \
  --old-checkout "$ORIGINAL_LILA_CHECKOUT" \
  --core-root "$DIAGNOSTIC_CORE_CHECKOUT" \
  --output "$NEW_SETUP_OUTPUT"
```
Only after independent operational admission on a distinct boot, preserve the original isolated RADV environment and run exactly one setup child. No RADV_QUEUE_DISABLE override.
```sh
set -o pipefail
python -m scripts.run_x369_step8_queue_transition run \
  --output "$NEW_SETUP_OUTPUT" \
  --gfx803-root "$GFX803_CHECKOUT" \
  --local-output "$LOCAL_CAPTURE_DIR" \
  --setup-only --accept-residual-gpu-risk \
  2>&1 | tee "$LOCAL_CAPTURE_DIR/step8-setup-only.log"
```
Expected result schema x369.step8-queue-setup-result.v1, gpu_children_started=1, vulkan_submissions=0, vulkan_dispatches=0. A positive receipt needs durable dispatch plan, correct queue flags, clean native close and independent host observation. If timeout, preserve last unmatched begin event from dashi.vulkan.setup.v1 / x369.stage.v1 and its parent spans. Do not retry, extend the deadline, promote checkpoint, or start training. Setup-only success is not numerical or physical learning acceptance. A future continuation must be separately sealed; this revision explicitly forbids train and original five-child run.

