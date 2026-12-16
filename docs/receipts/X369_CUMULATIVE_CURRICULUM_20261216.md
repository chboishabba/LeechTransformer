# X369 Cumulative Curriculum & GPU Cycle-Escape Receipt (2026-12-16)

- **dashiCORE commit**: `0293e5b1ba8197faf72cc2c06ea377dd5bb81944` (`fix-dev-props-4096-gen`, host preflight `/var/tmp/dashiCORE_host_acceptance_v4` `46/46 PASS_HOST_PREFLIGHT_ONLY`)
- **LeechTransformer base commit**: `16f6f5c4d7e891699a56f3e0a84621ebbbdbd598` (`fix-dev-props-4096-gen`)
- **Nix/RADV Runtime**: `/nix/store/gcsd5if1qbzlwq477ya4hpi5qwxv7vc6-gfx803-radv-nix-closure` (`libvulkan_radeon.so` `sha256: a9b48373a4151ccf49259f3919c6809f4770c7f3cd5df1a0ef5f24e6c02b8bc9`)

## 1. Cumulative Curriculum GPU Execution (`Stage 1 -> Stage 2 -> Stage 3`)

All three stages accumulated additively into one model (`weld-model.credit` + `weld-model.x369`) on the RX 580 GPU with `full_score_parity: true` and `native_device_execution: true`.

| Stage | Corpus Mix | New Transitions | Cumulative Mass | GPU Submit-to-Fence | Dev Exact (`16,128` TS dev) | Confirmed Event Exact | Long Suffix Exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | TinyStories (`ts_ext2_prep`) | — | `260,064` | — | `7,096` (`44.00%`) | `7,164` | `7,168` |
| Stage 2 | ~75% `OpenMathReasoning` + `Nemotron-Math-Proofs-v1`, ~25% TinyStories replay | `+516,096` | `776,160` | `902.08 ms` (`191` submits) | `7,161` (`44.40%`) | `7,196` | `7,209` |
| Stage 3 | ~95% `dashi_agda` + `dashi_lean4` + `Nemotron-Math-Proofs-v1`, ~5% TinyStories replay | `+258,048` | `1,034,208` | `1,144.89 ms` (`229` submits) | `7,152` (`44.35%`) | — | `7,168` |

- Chained Stage 2 + Stage 3 status: `PASS_OBSERVED_TWO_ACQUISITIONS` (`/var/tmp/x369_curr_s23_run/chain-result.json`), `discovery_workspace_builds: 1` across both acquisitions, Stage 3 terminal receipt `PASS_DEVICE_HISTORY_DISCOVERY` (`/var/tmp/x369_curr_s23_run/acquisition-2/receipt.json`).

## 2. 4,096-Token GPU Generation (`Stage 3` Checkpoint, Prompt `"Once upon a time"`)

Executed on RX 580 via `ResidentX369` against `x369_ternary_weld_generation.comp` (`2740417e965d5dda7c9e30a961c47312cbc3b3e948610ff2d9b38090593653b2`):

| Mode | Valid Tokens | Output & History Parity vs Rust | Unique Tokens | Repeated 8-grams | GPU Submit-to-Fence | GPU Throughput | Resident Wall Throughput |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | `4,096 / 4,096` | `true` | `48` | `4,025` | `216.742 ms` | `18,898.0 tok/s` | `18,761.7 tok/s` |
| `--cycle-escape` | `4,096 / 4,096` | `true` | `468` (`9.75x`) | `1,560` (`-61.2%`) | `469.116 ms` | `8,731.3 tok/s` | `8,712.1 tok/s` |
