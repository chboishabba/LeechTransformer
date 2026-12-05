# Gate F Instrumented Capture & `gfx803` Fault Handoff (`5012be2a`, 2026-12-05)

## Source Provenance
- **Original Leech-LILA**: Anatolii Kornienko, DOI `10.5281/zenodo.18784424` (DASHI extensions distinct).
- **`LeechTransformer` PR #5**: `5012be2a385272f2ccb3dcc002bf475f89c9dea2`
- **`dashiCORE` PR #4**: `6a47eb1bcc435c32c80fe679d87c6b0b33d3def5` (`4/4` native Vulkan stream tests PASS on RX 580 RADV)
- **`gfx803_compat_graph` PR #7**: `004d41004f7ff6383fe2d3b0e68145752565df99` (independent passive host & kernel collectors)
- **`dashi_agda` PR #1550**: `eb9cab367efcd0f7e9f486cca8108fea2e846c98` (`GuardedRoute.reweightedTrace` kernel-checked `222/222` PASS via `scripts/run_agda29_parallel_check.sh`)
- **Admitted Disjoint TinyStories Corpus**: `hf:roneneldan/TinyStories@f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (`cdla-sharing-1.0`), `4,096 × 64` train / `256 × 64` dev / `256 × 64` heldout (`0` cross-split/duplicate drops), `common_spec.json` SHA256 `24bb4e1808b609ea7ebef8eec7cc2bc728bcf016f4d79b387002aba4bdac9930`.

## Capture Identity
- **Boot ID**: `c8aac9e2-f33f-4771-850b-b8d88f9df998`
- **Kernel**: `Linux cachy-lambo 7.3.0-2-cachyos-bore #1 SMP PREEMPT_DYNAMIC`
- **Hardware**: AMD Radeon RX 580 Series (`gfx803` / `RADV POLARIS10`, Mesa `26.2.5`, Vulkan `1.4.354`, Torch `2.14.0+gitd70fd61`, HIP `7.16.26385`)
- **Flags**: `TMPDIR=/var/tmp X369_STAGE_TRACE=1 X369_STOP_ON_CHILD_FAILURE=1`
- **Exit Policy**: Halted immediately on failed child (`ValueError: failed child preserved; stop`); no retry or follow-up GPU child executed.

## Pre-Fault Verification
- `tests.test_x369_stage_trace`: `2/2 PASS`
- `tests.test_x369_spv_model` (`source_gate_spv.json`): `6/6 PASS`
- `audit-inputs`: `PASS` (`[4096, 64]` train, `[256, 64]` dev, vocab `2048`)
- Upfront `shader_admission.json`: `17/17` compute shaders compiled with `glslc` and validated with `spirv-val` (`PASS`)

## Decisive Fault Isolation (`PID 2555379`, `step: null`)
1. `10:14:48.837` (`mono 569648.698 s`): `child.command` (`scripts/x369_geometric_p0.py preflight ... --preflight-case registered_update`)
2. `10:14:53.664` (`mono 569653.525 s`): `child.identity` (`deterministic_algorithms: true`)
3. **Zero** `vulkan.*`, `source.*`, or training `step` events emitted afterward; `registration.json` and the candidate output directory were never created.
4. `10:15:11.733` (`mono 569671.594 s`, `18.07 s` after `child.identity`):
   - **Kernel (`kernel.jsonl`)**: `qcm fence wait loop timeout expired` → `The cp might be in an unrecoverable state due to an unsuccessful queues preemption` → `Failed to evict process queues` → `Failed to quiesce KFD` → `GPU reset begin!. Source: 4` → `BACO reset` → `VRAM is lost due to GPU reset!` → `GPU reset(39) succeeded!`.
   - **Async event thread `2555479` (`coredump_2555379_info.txt`)**: `rocr::core::Runtime::HwExceptionHandler` → `abort()` (`HW Exception by GPU node-1 (Agent handle: 0x3dbc6b00) reason :GPU Hang`).
   - **Main thread `2555379` (`coredump_2555379_info.txt`)**: stuck inside `at::native::_to_copy` (`donor.to("cuda:0")` in `scripts/x369_geometric_p0.py:258` `transplant()`) → `empty_strided_cuda` → `fill_empty_deterministic_` → `hipLaunchKernel` → `hsa_executable_freeze` → `rocr::RegionMemory::Freeze` → `rocr::AMD::BlitKernel::SubmitLinearCopyCommand` → `InterruptSignal::WaitRelaxed`.

**Key Conclusion**: Vulkan/SPIR-V had **not** opened a device or executed any shader inside `PID 2555379`. The KFD hang occurred strictly inside ROCm/HSA's initial `BlitKernel::SubmitLinearCopyCommand` during `hsa_executable_freeze` on `donor.to("cuda:0")` (under host memory pressure: `31 GiB` RAM with `7.4 GiB` available, `/dev/zram0` swap `12.3 GiB` used, memory PSI `some avg10=2.71 → 5.84`, `full avg10=2.45 → 4.92`).

## Preserved Off-Repo Artifacts (Not Uploaded Here)
- Local capture bundle (incl. 4.1 MiB `host.jsonl`): `/var/tmp/x369_gate_f_capture_20261205_5012be2a/`
- TrueNAS capture mirror: `/mnt/truenas/comet-net/experiments/x369_native_translation_20261126/gate_f_capture_20261205_5012be2a/`
- TrueNAS failed execution dir: `/mnt/truenas/comet-net/experiments/x369_native_translation_20261126/gate_f_spv_b64_5012be2a_20261205.execution/`
- System Python core (`357.9M`, not uploaded): `/var/lib/systemd/coredump/core.python.1000.c8aac9e2f33f4771850bb8d88f9df998.2555379.1796429711000000.zst`
- DRM devcoredump path: `/sys/class/drm/card1/device/devcoredump/data`
