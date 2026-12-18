# X369 RX 580 Throughput Receipts (>1M tok/s)

- **Branch (both `dashiCORE` and `LeechTransformer`)**: `research/x369-resident-token-stream-20261217`
- **Hardware**: AMD Radeon RX 580 (`gfx803-radv-nix-closure` / RADV)

## Verified Run Receipts (Archived in `train_logs/`)

| Run / Receipt | Script (`LeechTransformer`) | Workload | GPU-only (`submit_to_fence`) | Active Loop | End-to-End Wall | Generation |
| --- | --- | --- | --- | --- | --- | --- |
| [x369_resident_h2_summary.json](x369_resident_h2_summary.json) | `scripts/x369_resident_token_campaign.py` | Resident H2 credit (`5,182,580` transitions, 40×65,536) | **461,802,719 tok/s** (`11.22 ms`) | **221,722,184 tok/s** (`0.0234 s`) | **13,655,046 tok/s** (`0.3795 s`) | — |
| [x369_round19_train_summary.json](x369_round19_train_summary.json) | `scripts/x369_compositional_train.py` | 20-epoch GPU compositional `phi64_f3` training (`56,770,560` transitions, `30,896` matrices) | **48,528,023 tok/s** (`1,169.85 ms`) | — | **2,076,283 tok/s** (`27.34 s` incl. shard load) | — |
| [x369_resident_h45_summary.json](x369_resident_h45_summary.json) | `scripts/x369_resident_h45_campaign.py` | Resident H4.5 (`2,633,085` transitions, 11 batches) | **1,321,471 tok/s** (`1,992.54 ms`) | **1,256,880 tok/s** (`2.095 s`) | 843,152 tok/s (`3.123 s`) | **156,759 tok/s** (`1,024` tokens in `6.53 ms`, `gen_parity: true`) |
| [x369_round19_base_summary.json](x369_round19_base_summary.json) | `scripts/run_x369_scaled_shards.py` | 44M compositional base (`44,003,693` transitions) | — | `swar_forward`: 311,433 tok/s (`660.33 ms`) | — | 7,923 tok/s (`batch=8, steps=64`, `64.62 ms`) |

## Notes on Metric Separation
- **Training / Accumulation (`tok/s`)**: Parallel across all transitions in a batch on the RX 580 (`x369_ternary_credit_batch.comp`, `x369_ternary_quotient_train.comp`), exceeding **48.5M tok/s** for compositional `phi64_f3` training (2.08M tok/s wall) and **461.8M tok/s** GPU-only (**13.66M tok/s** wall) for resident H2 credit.
- **Autoregressive Generation (`gen_tok_per_s`)**: Sequential token-by-token step loop (`batch=8` or `batch=16`), measured separately (`156,759 tok/s` for H4.8; `7,923 tok/s` for full 384-D compositional `r9`/`k2`/`k1` readout with domain masking).
