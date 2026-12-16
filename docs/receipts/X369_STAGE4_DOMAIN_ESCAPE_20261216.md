# X369 Stage 4 Cumulative Run & Domain-Masked GPU Cycle-Escape Receipt (2026-12-16)

- **dashiCORE commit**: `9d0089798a5706cca6824bc86c809f61e75331a8` (`fix-dev-props-4096-gen`, host preflight `/var/tmp/dashiCORE_host_acceptance_v8` `PASS_HOST_PREFLIGHT_ONLY`, `receipt_sha256: 5e5c1e88889dc5d90cece8323f394a3d3d549828b9cefc6c29f3880cc48583e3`)
- **LeechTransformer base commit**: `d01339950b9a2aa6d747c98a79f5b0d88ee1247f` (`fix-dev-props-4096-gen`)

## 1. Stage 4 Cumulative GPU Execution (`1.81M` Transitions)

- **Corpus**: Error-scrubbed `Nemotron-Math-Proofs-v1` + `OpenMathReasoning` + `TinyStories` replay (`+772,191` new transitions, `+2,035` asset groups -> `1,806,399` cumulative transitions, `28,673` windows, `37,123,918` weighted rows).
- **Receipt**: `/var/tmp/x369_curr_s4_run/receipt.json` (`PASS_DEVICE_HISTORY_DISCOVERY`), `full_score_parity: true`, `native_device_execution: true`, `416` GPU submissions, `2,493.06 ms` submit-to-fence (`3,497.32 ms` GPU wall), `1,130.70 tok/s` child end-to-end (`bounded_rate_pass: true`).
- **Frozen `16,128`-token dev eval**:
  - `exact`: `7,175` (`44.49%`, up from `7,096` Stage 1 / `7,161` Stage 2 / `7,152` Stage 3)
  - `long_suffix_exact`: `7,194` (`44.61%`)
  - `selected_fibres`: `220` (up from `50` / `133` / `152`)
  - `repeated_state_prompts_128`: `30 / 64` (down from `63` / `48` / `52`)
  - `unique_token_sum_128`: `4,076` (up from `2,676` / `2,736`)

## 2. Domain-Masked `--cycle-escape` (`Stage 4` Checkpoint, `1,024`-Token Lean Prompt)

- **Mask**: Contrastive $\Delta_{\text{domain}}$ bitmask (`/var/tmp/x369_proof_domain_mask.json`, `640 / 2,048` proof/neutral tokens allowed), executed via `x369_ternary_weld_generation.comp` (`3cba4b9ba64f15eaf045443636e3392ef0b7ca33b8afca4778d4c478236d0a48`) with `100%` GPU/Rust parity:
  - **Unmasked `--cycle-escape`**: `238` unique tokens, `123.04 ms` GPU (`8,322 tok/s`), `PARITY=True` (bounced into TinyStories at `have h2 : := by`).
  - **Domain-masked `--cycle-escape`**: **`301` unique tokens (`+26.5%`)**, **`122.13 ms` GPU (`8,384 tok/s`)**, `PARITY=True` (stays in math/proof context past the first cycle boundary; zero `Error Message:` / `unknown constant` strings emitted).
