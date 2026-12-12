# Gate F `ca603439` Bounded Acceptance (Exit 0) & P3 Step-15 `comp_1.0.1` Crash Capture (2026-12-07)

## Contents
- `gate_f_step8_summary.json` — Complete exit-0 bounded Gate F scorecard on `ca603439` with isolated `Mesa 26.2.5-arch3.1` RADV under normal KDE/Wayland (`24/24` clean GPU children, `0` kernel faults, `prepare` `914.57 tok/s`, `spv_local` PASS proving Mesa `26.3.1` regression, `parity_spv_adaptive` `100%` PASS, baseline dev PPL `99.6670`, first production `step_000008.pt` at `943.83 tok/s`, bitwise-identical `model_sha256: 78ddd16b...`).
- `capture_metadata.json` — Structured metadata for the subsequent P3 chunk-2 (`step 8 -> 16`, `PID 330487`, Step 15) hardware timeout.
- `kernel_episode.jsonl` — All `125` kernel journal rows captured by the independent passive observer around `20:49:15 AEST` (`ring comp_1.0.1 timeout` attributed directly to `Process python pid 330487`, followed by `Failed to quiesce KFD` / `amdgpu_amdkfd_restore_userptr_worker` loop).
- `step15_stage_trace_tail.jsonl` — Last `120` `x369.stage.v1` events showing segments `74` (`0.99 ms`), `75` (`26.3 ms`), `76` (`29.4 ms`) followed by `vulkan.segment 77` returning after `3.449 s` (`ValueError`) before ROCm async event `SIGABRT (-6)`.
- `lease_state_330487.json` — Persisted `blocked` device-lease state including `coredumpctl info` stack traces (no binary `.pt` or core dumps committed).

Full raw capture mirrored on TrueNAS at `/mnt/truenas/comet-net/experiments/x369_native_translation_20261126/gate_f_capture_20261207_ca603439_step15`.
