# Step-8 Changed-Topology Initialization Timeout Capture (`7dd9cbf2` + `dashiCORE 32656cb5`, 2026-12-07)

Text-only forensic capture for PID `139625` (`preflight --preflight-case spv_model`, `queue_policy: graphics_compute_required`, isolated RADV `26.2.5-arch3.1`, boot `2708a364-cab5-417b-9c46-b773599dddd1`).

- `capture_metadata.json` — Boot UUID, pinned revisions, runtime provenance, and timeout summary (`0` kernel faults, `0` Vulkan submissions, `vulkan.dispatch_plan` never emitted).
- `pid_139625_stage_trace.jsonl` & `pid_139625_diagnostic.log` — Complete stage trace and diagnostic log through `vulkan.source_admission` (`begin`) and 90 s `TimeoutExpired`.
- `supervisor_fault_139625.json` & `lease_state_139625.json` — Latched `deadline_exceeded: true` sidecar and blocked lease state.
- `kernel_observation_139625.json` — Clean kernel interval receipt (`0` fault lines).
- `host_telemetry_summary.json` — Passive host `loadavg` and CPU/memory/IO PSI summary across the 90 s interval (`pmem = 0.00`).
