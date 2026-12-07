# X369 P0 — exact score obstruction and ordered port transport (2026-12-08)

The operator's single HIP-only crossed-score report (PID47013, same boot c1543976, clean exit, all prior ordered arrays reproduced) resolves the immediate source divergence. At layer2 / batch21 / corpus2288 / time54, literal state produces bits bec67e1f for both experts 0 and 3 and actual topk [0,3]. Factored state produces bec67e26 and bec67e19, strict gap -13 ULP = -3.8743019104003906e-7, actual [3,0]. Literal/prepared feature path bits equal at each crossed state. Cutoff ~0.170389. State drift max x ~2.056e-6, h ~1.013e-6. No guarantee of generic lower-ID tie ordering follows. Raw score receipt not yet ingested into GitHub; operator must preserve it and its actual supervised exit evidence.

## Exact no-solution result
At this registered step, literal ordered trace L and factored ordered trace F differ. A single untransported ordered observation V cannot satisfy V=L and V=F. This is a finite counterexample to the dual raw ordered equality contract. No native-only kernel fix, epsilon or sort can pay both simultaneously. Retain raw guard failure, source truth and exact original registered learning route/sign guard.

The selected-port data does admit a unique finite bijection P between charts because actual expert IDs are distinct and sets equal. P sends each literal slot to the registered slot with identical ID, and exact signs transport both directions. At the unique mismatching site P=P^-1=(0 1); all others identity. Weighted selected-port real contraction is equivariant under simultaneous permutation of IDs, signs, weights and values. Weights between the two actual executors are NOT bitwise equal, and no numerical or consumer equivalence theorem follows from the bijection alone.

New docs/tools/x369_signed_port_obstruction.py builds a non-admitting certificate from existing local source arrays and actual crossed-score/exit receipts. It validates FP32 bits, diagonal replay, exact source identity, original failed result, uniqueness, signed BIDI and all 48,384 sites. No GPU work and no acceptance flag change. Tests written, not executed on host. Do not upload source-reference.npz or model payloads.

## Consumer audit and paths to completion
Original learning consumer_cut_step uses registered source_observe and matches, both exact ordered route/sign guards. The original full admit has the additional independent literal ordered equality. route_reweight refuses any order change *within the registered cell* before using retained values/weights/signs; must keep that check intact. Its retained records contain slot-indexed payloads. A cross-executor observation transport cannot be applied to mutate a live route cell or relabel a candidate. An exact inverse permutation must apply to every slot-indexed observation; histories are indexed by expert, not selected-slot index. Any additional order-sensitive consumer needs separate proof or refusal.

Route A: keep both raw guards unchanged. Repair factored/native recurrence to reproduce literal arithmetic order, including native batch grouping and reductions, then qualify the changed registered executor; there is no justified uniform literal equivalence from the current factored arithmetic. A fallback near ties needs a certified enclosure of upstream literal states or full literal replay, not a local score-only tolerance. This is a source-level change and may cost the 900 tok/s objective.

Route B: explicitly authorize a versioned, proof-carrying cross-executor observation contract in full preflight: retain both actual ordered traces and raw mismatch, require an exact expert-ID bijection, exact sign transport, all aligned continuous gates, full source/native registered ordered equality, unchanged retained within-cell order guard and exact transaction/replay checks. This changes the independent literal preflight comparison from raw equality to equality under a witnessed change of selected-port coordinates; do not claim original raw gate passed. Needs explicit approval and complete consumer equivalence tests, not implemented as an admission rule.

Regardless of route choice, next engineering is persistent supervised HIP and Vulkan owners, exact revision message/retirement/rollback transaction and native head/interior/affine/route proposals with original schedule, split-resume, sustained 900 tok/s. Serial GPU compute and fresh HIP return are already physically executed, do not rerun setup or reboot while current lease complete. No promotion or new GPU work until exact remaining contract is chosen. Prior PR9 predecessor lease is no longer current after PID47013; any later controller must bind actual score-cross exit and original fenced result, not fake previous lease identity.

## Handoff
Preserve current complete lease and push score-receipt.json, result.json, lease-copy.json, run-start.json, observer/kernel/watch logs and CPU test receipt to evidence PR6. Run CPU tests and optional obstruction certificate using original retained files:
python docs/tools/x369_signed_port_obstruction.py --run "$PR9_OUTPUT" --cross /var/tmp/x369_route_score_cross_bc6649c9 --output /var/tmp/x369_signed_port_obstruction.json
Do not alter raw gates or execution pins.

## 8 December — exact transport versus consumer residual (P0 weld refinement)

Reviewed evidence PR6 a42101bb and learning PR5 196a4fee. The latter's
models/x369_spv_model.py admit() is the independent literal preflight
owner; it compares ordered IDs/signs, mixture in slot order, expert-indexed
history, logits, hidden, CE, objective, head credit, then actual registered
matches() and source/native revision and rollback checks.
scripts/x369_spv_learning.py matches() and
scripts/x369_geometric_learning.py route_reweight() must remain unchanged.
models/x369_fixed_recurrent_executor.py explicitly distinguishes ideal-real
selected contraction from literal floating-point reduction. Its step()
updates dense expert-indexed histories via active membership; slot
permutation is not a permutation of the dense history bank. The evidence
branch is nonmergeable against advancing PR5 and remains non-admitting.

**Exact algebra.** At a site with unique equal expert sets, let p(i) denote
the registered slot carrying literal expert i, q=p^{-1}. Pull back every
registered slot-indexed payload u by u_hat[i]=u[p(i)]. Reindexing the finite
sum proves sum_i wF[i]*vF[i] = sum_i wF_hat[i]*vF_hat[i] over reals;
scatter by expert identity commutes with the bijection, and inverse
pullback reconstructs original ordered payload. The two actual executions
are not thereby equal. The aligned contraction residual is exactly

    yF-yL = sum_i wF_hat[i]*(vF_hat[i]-vL[i])
          + sum_i (wF_hat[i]-wL[i])*vL[i].

For any vector norm, bound by sum_i |wF_hat[i]|*||vF_hat[i]-vL[i]||
+ sum_i |wF_hat[i]-wL[i]|*||vL[i]||. Add actual executor rounding residuals
separately; no global recurrent error bound follows from a single score
site. For top2 ideal-real softmax (source select_source_experts applies
softmax to selected logits), a literal tie and factored gap d give
one aligned weight deviation |sigmoid(d)-1/2| <= |d|/4. Here d=13*2^-25
so the ideal bound is about 9.686e-8, not a claim about actual FP32
weight bits. Distinct weights can change the mixture even when signed
expert IDs and values coincide. Hence no raw bitwise consumer equivalence
or universal learning equivalence follows from the port certificate.

**Proposed versioned cross-executor observation weld (not activated).**
For every layer/site and actual model/batch/revision, preserve raw literal,
registered and native order and original raw result. Require exact signed
bijection and inverse, all aligned slot-indexed payloads (including
mixture weights) under the existing applicable continuous comparison,
unchanged expert-indexed histories (no slot permutation of dense bank),
unchanged coverage/target counts and original continuous head/hidden/
logits/CE/objective comparisons. Retain raw native=registered IDs/signs in
matches, exact within-cell order refusal in route_reweight, exact replay,
full/reopened revision, rollback and original acceptance thresholds.
Never apply chart transport to relabel a live registered candidate or
replace selected weights, and never claim the old raw gate passed.
Actual consumers and all changed candidates still need original numerical
and transaction evidence. A separately versioned production admission
rule needs explicit authorization; this update changes no runtime code.

CPU verification: original test file blob
5777f4e0cba7a27ff88743f12eb7f85209c7f4f9 reproduced byte-exactly and
3/3 tests executed locally with copied transport/need definitions
(not a full repository import or the physical certificate). Additional
exact Fraction controls: 873 permutations over k=1..6, including
non-involutory cycles and both inverse directions; unequal-weight
counterexample; 625 residual identities and triangle bounds, all passed
in local Python/NumPy. Those controls are added to the unit test source.
No raw PID47013 receipt or source-reference.npz accessible here; no
claim that the complete captured certificate ran, no new GPU children,
no lease modifications, no CI, no production gate change. Preserve and
ingest real score/exit evidence locally. Continue persistent supervised
owner and revision transaction independently, keeping the original
900 tok/s and exact registered route/sign constraints.
