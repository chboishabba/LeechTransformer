# X369 resident campaign convergence

Core: 0941a2d0b2d88a75066d37e66c462be9db4482fd (packed discovery wire and resident page admission).

The Stage 4 observed checkpoint remains the starting point (1,806,399 transitions).
The physical campaign target is approximately 700,000 newly learned target
transitions per second across one complete 3,600 second run, including
initialization, all transfers, verification and final checkpoint publication.
At that rate the hour admits 2,520,000,000 transitions. Report distinct
source coverage and replay separately; weighted score visits are not tokens.

## This change

- Streamed native plan/preview CLI accepts a .bin output path and encodes
  X369DP01: 8-byte magic, u32 shard count, per-shard score/decision offsets
  and page count; each page has five u32 fields (vocab, digits, prior-score
  count, row count, request count), then six-word rows and seven-word
  requests, all little-endian. Legacy JSON outputs remain for old fixtures.
  The candidate retains the historical dispatch.json filename for receipt
  compatibility; the payload is binary and magic selects the decoder.
- Typed numeric views preserve full admission, ordering, source and
  dependency checks. The first acquisition preview replaces the duplicate
  first plan. Both chain packets are admitted before creating the device.
  Capacity is derived from admitted extents rather than scanning again.
- The same native replay, device score checks, checkpoint receipts and
  independent display supervision remain. No qualified checkpoint is edited.

## Remaining critical path

This is a transport and duplicate-work change, not a device-owned adaptive
learner. The present two-acquisition path still builds each future plan on
the CPU, scans retained credit and replays full tables on the CPU. It
cannot claim the one-hour target. The existing 256M chronological mass cap
also cannot admit a 2.52B unique-transition campaign. Work limits cannot be
lowered merely to relabel the same computation.

1. Weld the existing persistent feature and recursive event-credit caches
   into the running history owner; update sufficient statistics by delta,
   retain exact group roles and close dependent baseline invalidation.
2. Lower affected-fibre discovery, candidate fitting, confirmation and
   adaptive selection/commit into resident bounded GPU queues. Keep
   allocations and productive learned state live across acquisitions;
   transport only delta evidence and periodic checkpoint state.
3. Separate cumulative mass and active extent with checked wide counters
   and bounded archive/index storage. Prove split-invariant replay and
   exact resume against the original receiver. Keep full native replay
   as a qualification mode, not routine work per acquisition.
4. One supervised timed campaign: start before setup, stop after final
   durable checkpoint; measure new targets / whole wall time, GPU active
   time, CPU preparation, H2D/D2H, workspace builds, archive scans, and
   checkpoint-resume parity. Report frozen dev and heldout generation and
   Lean/Agda kernel outcomes. Do not substitute the radix-only credit
   benchmark or original B64 lane for history learning.

Local checks: Python packed decoder/legacy payload parity, extent and
capacity agreement, truncated/extended/invalid packet refusal; Python
syntax checks for the modified glue. Rust compilation and physical
qualification remain unpaid in this environment. No CI invoked.
