# P0: step8 bank ownership and HIP–Vulkan transition isolation (8 December 2026)

## Incident and boundary
Operator report (PID 167326, local commits 502912a6/4afa7eb5; not present in remote PR #6 at audit): on the already-faulted boot 2708a364, explicit same-boot setup-only requalification was followed by another 90s SIGKILL. HIP upload completed in 304ms; RADV device/queue creation and six allocations succeeded. Last unmatched span was vulkan.setup.pack_bank embedding, before any Vulkan submission. Zero observed GPU faults does not certify retirement or identify exact HIP/ROCr/kernel synchronization defect. The earlier PID 139625 incident is independently committed on PR #5 at 196a4fee. Preserve both incidents. No further same-boot requalification, no automatic GPU run. This branch starts from 0f407e70; it does NOT import the unreviewed local lease changes. Ordinary lease/boot guards unchanged, prior incident boots refused. Do not merge or force-update the locally diverged setup branch.

## Implemented architecture
- Prepare loads the literal original step8 checkpoint on CPU, validates original model digest, enumerates literal bank recipes using the actual recurrent packed_layout owner, preserves signed zero, transposition, tied object/storage aliases, dtype, shape, stride and buffer hashes. Publishes initial-bank-snapshot.json (metadata and bank hashes only), source-bound in plan.json. No GPU children.
- Child reconstructs same CPU snapshot before HIP upload, compares the complete prepared manifest, verifies actual uploaded model and all buffer bytes and topology before Vulkan opens. F.normalize of the resonance basis remains the original HIP operation with its original FP32 bytes; synchronize HIP before Vulkan creation. Do not substitute CPU normalization. Upload verification deliberately still performs D2H before RADV opens; this is an acceptance cost, not a claim of zero-copy.
- ResidentAR bank declarations consume immutable byte-backed NumPy views, checking exact live signatures and packed tensor layout. All banks must be covered. Initial bind input materialization is exercised, including tied banks, without invoking original pack callables or submitting work. Initial loader and per-bank loaders are recorded before the manifest. Manifest includes all statically recorded programs, upload/download sets and native bank seal.
- Setup-only prohibits bind and Program.run. HIP model digest is checked again after Vulkan close. The prior source guard, exact checkpoint and 900 tok/s production floor are unchanged. No learned checkpoint may be produced by this diagnostic revision.
- Additional stage spans classify dirty-bank and input readback, credit upload, candidate mirror, tied embedding-tail and coordinate readback in the existing owner. These are instrumentation, NOT a dynamic interoperability solution.

## P0 ledger
| Gate | Status |
|---|---|
| Literal source bank catalogue and materialization | implemented; isolated CPU controls passed |
| Original CPU checkpoint snapshot | implemented; exact host checkpoint preparation pending |
| Original HIP-derived basis before RADV | implemented; device execution pending |
| Immutable initial bind inputs without repack | implemented and CPU controls passed; native submit intentionally forbidden |
| Source fingerprint and alias topology | implemented; native upload verification pending |
| Static recorded program manifest | implemented |
| Dynamic transfer boundaries | audited and instrumented in ResidentAR; source guard still has HIP operations |
| Authoritative dynamic revision | design below; not implemented or qualified |
| Numerical parity / split resume / throughput | not reached |

## Dynamic transaction and terminal closure
The existing scripts/x369_spv_learning.py consumer_cut_step is the owner of the original absolute step schedule: odd native head proposal, t%4==2 final affine when present, t%8==4 route credit when present, otherwise original signed/native coordinate. Existing source_observe and final local guard remain authoritative. Do not replace the original numerical acceptance with Vulkan-only self-comparison.

Represent a parameter revision as source tensor names/storage alias group, committed CPU byte digest, source mutation signature, affected bank recipe hashes, earliest dependent retained cut, exact input identity, and generation-bound completion evidence. Stage a candidate from the committed revision, materialize exact changed words/banks once in the owning runtime, publish to the other only after explicit completion and verify all affected aliases/cut invalidation. Compare existing route IDs, signs and actual objective under the original source acceptance. On rejection restore the exact committed source and invalidate speculative resident revisions; never publish an unretired candidate. For tied native head proposals use the shader-produced flat candidate and the already committed positional tail instead of a new HIP tail readback, only once alias and unchanged-tail evidence is established. Full source reference and proposal computations still use HIP and cannot simply move to CPU; removing concurrent HIP/Vulkan runtime dependencies requires an independently qualified interop contract or a single native executor with proven reference equivalence. Repeatedly destroying/reopening devices is not assumed safe or performant. Do not claim 900 tok/s before the actual sustained run. This is the remaining substantive architectural gate.

## CPU test evidence
The committed snapshot blob 42608f68dfb8d58409d4f985626ed07aaea221fd and test blob a8d45dede47657a3373f675f75790f3b9e0230dc were copied into an isolated local CPU test environment, git hash-object matched both, and 6/6 unittest methods passed using PyTorch 2.10.0+cpu / NumPy 2.3.5 with a synthetic source-shaped model, extracted layout/digest functions and no-op trace. This is NOT a full checkout, actual Leech fixture or GPU test; run the committed tests against the real checkout locally. No CI.

## Operator handoff — CPU ONLY for now
Use exact sealed branch (not merge/rebase), unchanged original ca603439 and core bfb15a46. Run:
```sh
python -m unittest discover -s tests -p 'test_x369_bank_snapshot.py' -v
python -m unittest discover -s tests -p 'test_x369_queue_transition.py' -v
python -m unittest discover -s tests -p 'test_x369_spv_model.py' -v
python -m unittest discover -s tests -p 'test_x369_parallel2_contract.py' -v
python -m scripts.run_x369_step8_queue_transition prepare \
  --spec "$ORIGINAL_GATE_F_ROOT/spv_adaptive.json" \
  --parent-run "$ORIGINAL_GATE_F_ROOT/spv_adaptive/ar_adaptive_unified" \
  --old-checkout "$ORIGINAL_LILA_CHECKOUT" \
  --core-root "$DIAGNOSTIC_CORE_CHECKOUT" \
  --output "$NEW_BANK_SNAPSHOT_OUTPUT"
```
Fresh output; retain the failed diagnostic directories. Return prepared plan and initial-bank-snapshot.json (no parameter binaries). Do not run the device child until the local same-boot requalification implementation and second fault evidence have been ingested/audited, blocked lease retained, and a distinct independently admitted operational boot is available. Existing 90s deadline remains unchanged.
