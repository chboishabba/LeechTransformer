# X369 P0 — integrated coherent C3 forward-only block/federated learner
30 Nov 2026. Controlling extension of X369_P0_READY_TO_USE_20261129.md.
Original Leech-LILA: Anatolii Kornienko (DOI 10.5281/zenodo.18784424).
Dust: Dahal, Mandal, Gülbahar, Vegesna. DASHI/JMD geometric constructions
retain their original attribution and distinct types.

## Disposition and actual starting state

Primary deployment is our recovered geometric language model, not a fresh
original dense run. Prior operator-accepted 0df360a source and runs stay
immutable. Stable 3e-5 step10 PPL 139.6212 vs warm 146.9854 (same old dev);
top1 declined. Native AR synchronized cache probe 7.96–9.14x on two prompts/
checkpoints, not an original-vs-DASHI benchmark. Expanded 1024/64/128 Agda
windows preflight accepted; actual extended training results not supplied.
Do not interrupt ongoing accepted AR learning or inspect holdout.

Actual accepted route was c2_invariant, not fitted C3 merely because
formal DASHI is 369. Reuse exact zero-coefficient R4 coherent C3 transplant
(models/x369_fair_c3_residual.py) preserving all old tensors/caps; native
initial logits, hidden and histories must match exactly on fit probe.
If a genuine already-fitted coherent C3 checkpoint is available use it
explicitly; no selection by heldout. C2 sign remains and C3 adds relational
phase, not an asserted learned semantic group action or C3^2/E8 equivalence.
New source and objective require a separate warm registration; old
optimizer and cursor not transplanted. New-run continuation is exact
registered model/optimizer/RNG/cursor reopening within its fixed horizon.

## Reuse / reverse-solve ledger

| Endpoint | Existing owner | New source weld | Outstanding native/analytic boundary |
|---|---|---|---|
| C3 language | original R4 zero transplant and fitted-delta restorer | coherent C3 target in actual learner | native initial parity, nonzero learned phase, actual quality |
| Forward-only affine | DustFinitePopulationCovarianceExact, C3 charts, ConsumerFibreRepairExact, shared unary score gauge | exact-real readout CE contraction, complete final even-affine CE differential (LayerNorm) and full objective replay | native parity, actual learning efficiency, resonance analytic derivative optional |
| Hidden forward-only | original Dust/SPSA comparison, R4 relative-score and route-capacity exact proofs | retained boundary + signed rank-one triad coordinate, no unary gauge, late-first schedule | general whole-network efficient local credit, embeddings/positions, observed route-cell changes and residuals; scalar exploration not full gradient |
| Block denoiser | FederatedStreamingBlockRefinementFiniteExact, original LeechGPT attention/history | real masked-token objective, causal committed prefix, bidirectional candidate block, independent history fan-out | trained quality, schedule calibration; no claim full general diffusion convergence |
| Cached block | prior synchronized AR KV/history owner | immutable prefix KV and history reused across all candidate revisions, candidate-only rectangular attention | native full vs cached trace/ID parity and FP error bounds |
| Same-card owners | PR4 execute_selected_subset, exact selected-history transport and weighted rejoin | multiple allocated worker modules with disjoint ownership, actual whole recurrent and multi-round ABBA comparison | same-device throughput/memory, CPU/GPU and independent-process RPC later |
| Local learning | prior signed residual/consumer rejoin and PR4 selected-only execution | worker coordinate proposal, actual source replay, accepted revision rejoin, alternating source C3 and local owner updates | native learning/continuation parity, multi-worker concurrent proposals, durable authenticated commit/retry/failover |
| Comparative efficiency | earlier Dust comparison, teacher-free export and warmed ABBA owner | same warm model AR/block x geometric/AdamW, optional two owner arms | empirical matched quality/time/memory/bytes, independent original author comparator later |

Previously inspected master owners: ConsumerDescentMinimalObserverExact,
ConsumerFibreRepairExact, DustFinitePopulationCovarianceExact,
FederatedStreamingBlockRefinementFiniteExact; PR4 7a94a79 selected executor;
PR5 R4 source, affine/phase and punctured-pair relative score constructions;
DASHI PR1550 X369ForwardOnlyBlockRefinementExact. No universal hidden
Jacobian, arbitrary-word sufficiency or WAN convergence inferred.

## Actual source semantics

scripts/x369_geometric_learning.py: no backward on geometric arm.
Untied head CE derivative (P-Y)^T H/N from observed values; no perturbation.
Final even affine uses explicit real LayerNorm differential on final
residual and affine input, whole W/b proposal (CE derivative only),
actual CE+resonance acceptance through last block replay. Other steps
probe signed C3 rank-one coordinates on frozen full prefix boundary,
not a truncated magnitude chart; C3 relational half only (unary ideal
score gauge excluded), late-first, retain DC and both signed phase
components. Source hidden operations are nonlinear; coordinate probes
are not an exact full hidden gradient, and optimizer does not update
embeddings/position tensors. Source head and affine use deterministic
eval mode, no dropout or orientation STE; AdamW control uses same eval
objective. Measured fit-objective nonincrease does not imply dev progress.
For p earlier blocks and s affected blocks, four-probe block count
p+4s vs 4(p+s), saved 3p. Final affine p+2s (s=1) plus direct contractions.
No native speed claim from counts.

Block objective masks actual token embedding to zero AND erases the
token ID, no new vocabulary. Explicit fixed prefix and absorbing-mask
corruption levels; predict actual masked target positions, no AR
label shift. Prefix attends causally only to prefix; candidates attend
prefix and all candidate positions. At each layer, candidate histories
fork independently from the same committed prefix history; never
advance source with speculative history. This is an explicit new
denoiser semantics, not equivalence with original AR. Fixed positive
confidence commits decrease remaining mask count to zero; no remasking
convergence claim. Full refinement recomputes prefix; cached refinement
retains immutable prefix KV and histories, computes candidate-only
rectangular attention and reopens histories each round. R rounds save
(R-1)*prefix positions per layer of prefix computation, not all attention
FLOPs or wall time. Native FP grouping may differ. Full reference remains.

scripts/x369_local_geometric_federation.py: logical owner instances
with disjoint selected experts/transitions, source-only routing and
mixture weights, independent histories, expert-ID reduction order,
whole recurrent rollout, warmed ABBA single-rollout timing plus
multi-round candidate output/trace comparison. Owners are modules in one
process on one GPU, not physical nodes; model and owner copies coexist.
Actual owner-local learning probes an active selected expert parameter
on owner, evaluates suffix, proposes signed direction; source replays
and commits only strictly improving fit objective, otherwise both revert.
Owner/source tensor equality required. Alternating schedule: odd source
C3 relational coordinate + head, t mod4=2 actual active expert owner,
t mod4=0 final even affine. Owner copies recreated at process restart
from committed source. No worker reverse-mode graph; not FedAvg, no WAN
network or durable commit claim. Default two logical workers, later 4
where actual expert count permits, then physical CPU/GPU with PR4 RPC.

scripts/x369_geometric_p0.py: native new checkpoint owner, no CPU
fallback; eval and train branches from same source, fixed sampler,
full checkpoint/trace/optimizer (None for geometric/federated)/RNG,
SHA chain and reopen; per-action immutable receipts. AR and block eval
domains separate, both available for every arm. Masked exp(CE) is NOT
autoregressive perplexity. Eval shards one per invocation, cumulative
full dev only. AR and block full/cached/probe inference. Registration
pins method/objective/source/prefix/rounds/seed/sigma/shard size, training
owner groups for federated arm. No horizon extension, no F5.

## Native validation / campaign order

Run in a NEW clean current PR checkout, same native gfx803 environment.
Do not change accepted old run spec or source. Obtain explicit warm
spec by existing stability planner from chosen accepted checkpoint
(e.g. stable step10, no best-score search), --lr-scale 1 to preserve
actual 3e-5, --scope all_active; optionally use already admitted expanded
corpus and provenance. Preserve prior run and optimizer. Then prepare
new source-bound spec with actual clean HEAD, absolute asset paths.

```sh
# NEW_CHECKOUT current PR, OLD_CHECKOUT accepted pinned old source.
# WARM_SPEC is NEW, already receipt-bound by x369_p0_stability.py.
cd "$NEW_CHECKOUT"
python -m unittest tests.test_x369_geometric_p0
python -m scripts.x369_geometric_campaign prepare \
  --spec "$WARM_SPEC" --old-checkout "$OLD_CHECKOUT" \
  --source-head "$(git rev-parse HEAD)" --steps 20 --chunk-steps 1 \
  --output "$NEW_SPEC_DIR"
# Start primary new path alone (one or more fixed arms; immutable selection).
python -m scripts.x369_geometric_campaign advance \
  --spec "$NEW_SPEC_DIR/spec.json" --output "$C3_RUNS" \
  --arm block_federated --prefix 32 --rounds 4 --workers 2 \
  --sigma .001 --eval-rows 4 --chunks 4 --every 5 --timeout 90
```
This initializes full dev AR and block baseline (one bounded child per
shard), trains four one-step chunks, covering router/readout, actual
owner, and final affine. Baseline can take many children for 64 rows;
use predeclared small disjoint dev for initial engineering smoke only,
then actual expanded domain for learning. No subset reported as full
expanded dev. Repeat command on same directory to continue, evaluate
at fixed milestones. Direct per-arm CLI with SAME parameters can
inspect and generate at any committed step:
```sh
timeout 90s python -m scripts.x369_geometric_p0 generate \
  --spec "$NEW_SPEC_DIR/spec.json" --output "$C3_RUNS/block_federated" \
  --method federated --objective block --prefix 32 --rounds 4 \
  --workers 2 --sigma .001 --eval-rows 4 --prompt 'The theorem' \
  --max-tokens 8 --decode probe
timeout 90s python -m scripts.x369_geometric_p0 federation \
  --spec "$NEW_SPEC_DIR/spec.json" --output "$C3_RUNS/block_federated" \
  --method federated --objective block --prefix 32 --rounds 4 \
  --workers 2 --sigma .001 --eval-rows 4
```
Default compare campaign (new output) includes ar_geometric, ar_adamw,
block_geometric, block_adamw; optional ar_federated, block_federated
via --arm. Start with actual user target block_federated; comparative
arms are not prerequisite to ordinary learner use. Same input rows,
seed, initial model, steps and fixed dev domains; scored target counts
differ by corruption, so compare wall/time/target and same-domain
quality, not masked-vs-AR PPL. No model winner or holdout selection.
Each native child <=90s; multi-child campaign not 90s total.
Preserve orphan checkpoints on timeout, do not overwrite. Old source
strict identity and newer source strict identity each independently.
Actual CPU regression, native test and Agda kernel still required.

## Proof and validation receipts

DASHI X369ForwardOnlyBlockRefinementExact source-written: full signed
triad inverse, prefix factorization and candidate consumer transport,
rank-one affine perturbation identity, operation counts, constructive
finite first-mask-site termination (actual confidence batch scheduler
still separately validated). Reuses existing typed consumers and
finite streaming/revision admission; no universal nonlinear future
sufficiency. Independent authoring-environment CPU float64 checks
18/18 direct head/affine/LayerNorm contraction comparisons to autograd
on small matrices (three widths, masked/unmasked), independent SymPy
3/3 exact triad inverse checks. NOT execution of repository tests.
tests/test_x369_geometric_p0.py source fixtures cover C3 transplant,
prefix factorization, head credit, mask isolation, independent branch
history, no-AD objective acceptance, cached candidate parity, final
affine acceptance and source-owner join. All repository regressions
and Agda kernel unrun in this tranche. No new GPU acceptance, no
learned diffusion quality, no accepted native owner-training result.
Do not extrapolate same-card frozen parity to physical network or
assume current efficiency better than original without matched evidence.


## CURRENT — final C3 route-cell contraction; native execution frontier

Reopened actual model source, selected executor, C3 feature owner, R4
transplant, source/optimizer contracts and formal consumer owner. The
last layer's activation input is fixed by earlier blocks; selected
expert output and transition use unweighted local output. On a fixed
ordered route cell, mixture weights do not enter history transition.
Therefore a change confined to the last-layer C3 score head has the
same local histories as long as selected IDs stay fixed at every site.
For score feature phi_i, selected output y_i, incoming CE credit g,
v_i=<g,y_i>, w=softmax(score), exact-real derivative is
sum_i w_i (v_i-sum_j w_j*v_j) phi_i. At top2 this is
w(1-w)(v1-v2)(phi1-phi2). This annihilates common unary features
and contracts all relational coordinates, not one rank-one probe.
The full hidden gradient through arbitrary changed routing cells or
earlier blocks is NOT asserted.

90e8a39 adds opt-in selected credit observation to actual source step
(no second expert execution, default untouched); 4e9e2e8 implements
final_raw_credit, final_route_observe/credit/step. On first odd visit
to the final layer (step 1 then every 2*L steps), use whole C3 score
contraction, two last-block evaluations plus one retained prefix,
not four suffix probes. Source replay requires exact ordered selected
IDs and incoming/outgoing histories at all observed sites and strict
improvement of the actual fit objective (CE + resonance); rejected
proposal restores original tensor. Other odd steps retain C3
coordinate + head, t mod4=2 owner step, t mod4=0 final even affine.
The route update may reject, including due to native FP ties, or
be exactly zero. Report actual norm/change/acceptance; no fabricated
learned phase. The earlier C3 coefficient can be zero at start.
The direct derivative is conditional in real arithmetic; native
rounding and route changes remain guarded, not a global differentiable
top-k claim. 9e9bb65 adds full actual AR/block regression against
autograd (batch2), cell replay and observer cleanup.

Independent local CPU float64 contraction checks 6/6 PASS, max absolute
difference 4.44e-16 (synthetic fixed selected feature/output matrices,
three shapes and masked/unmasked); separate SymPy top-two polynomial
identity PASS. Not actual LeechGPT regression or native performance.
DASHI proof topTwoRelativeCredit and historyCellTransport source-written
(f852b32,8e306a2); kernel unrun.

### Run-readiness decision

Proceed to local validation NOW. The new source is committed and the
remaining *decisive* uncertainties concern actual fitted/native execution:
strict C3 transfer parity on real repaired language weights, whether
route/owner/affine proposals actually change weights and improve fit/dev,
native cache/full refinement and same-card owner parity, time/VRAM and
learning behaviour. More algebra alone cannot establish these empirical
endpoints. This is readiness to run and diagnose, not production
acceptance, nor a claim all mathematical research exhausted.

First execute the committed tests and kernel module, then the actual
block_federated first four one-step chunks as above (step1 full route,
step2 owner, step3 head+coordinate, step4 affine); keep fixed corruption,
sampler, actual working 3e-5, same-card two owners. If strict proof/test/
native guard refuses, preserve error and artifacts; do not force route
changes or silently substitute dense. Whole 64-row dual evaluation is
expensive; for initial engineering smoke use a separately registered
small disjoint dev or direct four train invocations with unchanged
registration; later complete full AR/block dev at declared milestones.
Record actual owner/source update and cache/refinement receipts.
No requirement to finish full hidden-credit, C3^2/E8 or WAN durability
before this test. Native 90s per child, no CI. Accepted old AR runs and
optimizer remain unchanged. New model source changed, so restore any
historical R4 delta in its original source checkout before binding a
full compatible language checkpoint; do not bypass original fingerprint.
All new regression modules unrun here. No new GPU or Agda kernel claim.


## CURRENT — first native C3 block-federated operational acceptance (30 Nov)

Operator report section 56, executed pinned 0ed6fd2. Raw local receipts
and full error logs are not accessible in authoring environment.
Warm donor stable step10. Baseline AR dev 2016 targets CE 4.938933,
PPL 139.6212 (matches prior stable baseline to reported precision).
Block dev 688 masked targets CE 6.850057, exp(CE) 943.9349. These are
different scoring domains; do not compare as the same perplexity.

| Step | Actual forward-only mechanism | Reported observation |
|---|---|---|
| 1 | Final C3 route head | fixed ordered route/history cell retained, gradient norm 2.44e-4, objective 6.756180 unchanged at reported precision |
| 2 | Owner1 expert1 first affine | proposal accepted, fit CE 5.579581 -> 5.579575 |
| 3 | Layer10 C3 coordinate plus readout | head accepted, fit CE 7.440268 -> 7.437623, objective delta -0.002645 |
| 4 | Final even affine | accepted, gradient norm 0.53489, fit CE 6.549729 -> 6.549719 |

All backward_calls=0; peak allocated GPU memory <267 MB (not whole-card
physical VRAM usage). Nonzero gradient and unchanged displayed objective
on step1 do NOT establish route_accepted or an actual C3 tensor update.
Step3 head acceptance is not coordinate acceptance; read the actual
accepted_sign/route_accepted and tensor digests before claiming learned
C3 phase. Different fit batches/corruptions: do not plot these four
CE values as a common-domain learning curve. No post-training dev
measurement in report. No original-vs-DASHI training efficiency claim.

Native step4 generation: 8 tokens, 4 rounds, full 1.010s (7.92 tok/s),
cached 0.465s (17.22 tok/s), same IDs and complete revision trace,
2.17x observed probe speedup. Not warmed ABBA end-to-end diffusion
vs AR comparison, nor universal cache equivalence/quality.
Native step4 two same-card owners {0,2}/{1,3}: zero reported logits,
hidden, history discrepancy, same argmax and identical refinement
trace. Actual owner proposal accepted in step2. No independent-process,
physical network or durable distributed transaction acceptance.
Specs/receipts mirrored to TrueNAS per report; binaries untracked;
original YM changes preserved. No new local execution by author.

### Regression / proof disposition

Operator's Agda checks exited 42, including DustTwoProbeCenteringExact,
DustHeadBatchCenteringExact and the integrated module. Full/P0 unit-test
invocations include cancellation and exit1; no complete PASS receipt.
Exact failing diagnostics absent from supplied report, so no root cause
or specific unit failures inferred. DASHI 2830956 removes unused
Repair/Dust/Stream imports from X369ForwardOnlyBlockRefinementExact:
the actual integer ring bodies and prefix consumer sufficiency use only
their real dependencies. Independent rational Dust owners retained,
not marked accepted or bypassed as satisfied. Recheck isolated proof
module and separately repair/test Dust using actual error output.
No Agda acceptance from import cleanup. Do not touch original YM tree.

### Next native action: measure sustained learning, not more tiny probes

Preserve the exact native source checkout 0ed6fd2 and existing campaign
spec, output and cadence; newer commits are documentation/formal
source changes, not grounds to reset native source identity or optimizer.
Continue existing block_federated via same original advance invocation,
first --chunks 1 (step5 and fixed full AR/block dev), then --chunks 5
(step10), then toward registered step20, if each gate succeeds.
All original --arm, --prefix, --rounds, --workers, --sigma, --eval-rows,
--every and spec/output values remain identical; only invocation chunk
budget changes. Each native child <=90s. Compare full fixed AR dev to
4.938933 and masked dev to 6.850057 separately, actual scored tokens,
accepted/rejected route/owner/affine updates, wall time and memory.
Do not compare different fit rows/corruptions as a curve. Keep holdout
unopened. No fresh original LILA run required. Run larger admitted
Agda/mixed corpus as separate registered warm branch after native
stability, not silently change current corpus. Existing AR stable run
remains available. Optional matched block_adamw/block_geometric and
cached AR controls on common domain/prompt/cost are required for
comparative claims, not first-use prerequisites.

P0 operational block-federated scope accepted by report; sustained
development improvement, nonzero C3 learned phase, output usability,
matched forward-only efficiency, independent processes/CPU-GPU and
kernel/regression acceptance remain explicit. Native evidence now
guides geometric refinement; do not gate ongoing accepted AR or
bounded C3 trials on unrelated Dust or YM proof completion.


## CURRENT — route-cell geometric replay and read-only accepted-run observer

Operator accepted four-step native 0ed6fd2 run; no new local step5/10
receipt supplied. Continue that original pinned run unchanged as above.
New implementation is a separate future source revision, not a replacement
for its existing registration.

9b6f9b1 scripts/x369_geometric_pinned_observer.py: direct-path observer
from NEW checkout, imports actual OLD checkout owners, authenticates
registration, source and committed checkpoint chain, uses lock and
separate immutable output. Phase audit reconstructs exact initial model
digest, opens every committed checkpoint through specified step, records
per-layer residual coefficient change, unary norm, relational norm,
triad DC and centered phase norms/nonzero counts, actual acceptance
fields. Coefficient presence is not proof of functional phase effect
or learned semantic C3. Federation action uses the accepted source
executor and arbitrary allowed logical owner count (four for this model).
This avoids changing the training registration's two owner groups to
test four at inference. Still same process/card, no distributed speedup
claim. Use original native environment, absolute paths:

```sh
timeout 90s python "$NEW_CHECKOUT/scripts/x369_geometric_pinned_observer.py" phase \
  --checkout "$OLD_C3_CHECKOUT" --spec "$C3_SPEC" --run "$BLOCK_FED_RUN" \
  --step 4 --output "$NEW_PHASE_RECEIPT"
timeout 90s python "$NEW_CHECKOUT/scripts/x369_geometric_pinned_observer.py" federation \
  --checkout "$OLD_C3_CHECKOUT" --spec "$C3_SPEC" --run "$BLOCK_FED_RUN" \
  --step 4 --workers 4 --length 8 --output "$NEW_FOUR_OWNER_RECEIPT"
```
For long chains the phase audit may exceed 90s; initially use step4.
No F5 or heldout access, no checkpoint mutations. New observer unrun.

0135974, ee37269: final-layer route update now reuses actual selected
unweighted expert outputs and outgoing histories when probing different
score coefficients on a fixed ordered route cell. Each site requires
identical incoming activation/history and selected IDs; retains original
expert-ID index_add reduction order, exact selected signs and histories.
Replay at unchanged weights must match actual baseline bitwise.
For all candidate scales, recompute original router and mixture, not
expert FFNs/transitions. Block attention/even path still reruns.
Use clipped original gradient scale and normalized coefficient-space
radius sigma, half and quarter radius; choose strictly lower combined
FIT objective within cell, no dev choice. Source must independently
reexecute chosen proposal, agree bitwise with retained replay and
retain route/history cell, else revert. At most two full final-layer
expert executions regardless of number of scales; retained replays
still cost routing/attention/readout and memory. The theoretical
factorization is conditional, not native speed claim.
This targets prior tiny route gradient (2.44e-4 times 3e-5 gives
~7.32e-9 coefficient step norm, not a demonstrated effective logit
change). New radius proposal is a changed optimizer rule and requires
new explicit warm registration. Do not retrofit into accepted 0ed6fd2
run or call it exact optimizer continuation. Record actual accepted
scale, coefficient delta norm, all refusals and full source replay.
290f27c adds regression with forbidden expert/transition calls during
retained replay. New implementation/tests unrun; earlier failed P0
and kernel diagnostics remain outstanding. Complete same-domain dev
at step5/10/20 on original branch in parallel, then use actual evidence
for a longer new branch. More proofs cannot determine fitted learning
or measured speed. No new GPU acceptance.


## CURRENT — final route boundary and total objective; execution handoff

No new workstation receipt beyond the four-step 0ed6fd2 campaign has
been supplied. Continue that existing registration unchanged. New
optimizer changes are a separate warm registration, not exact resume.

edaada79: retain final-block attention residual and scaled even-channel
output via actual source observation. For each fixed ordered route
site, recompute source routing scores and mixture weights; retained
incoming histories are justified by induction because the unweighted
expert transition does not depend on mixture weights. Block candidates
branch from the same retained prefix. Rejoin in actual expert-ID
index_add order, preserve the source arithmetic association
residual + (expert_mixture + scaled_even). Only final normalization,
readout and objective are recomputed after reweighting. No attention,
block normalization, even FFN, expert FFN or history transition is
executed per retained trial. Unchanged baseline must agree bitwise;
changed route refuses; selected proposal must still agree bitwise
with independent full source replay and strictly improve fit objective.
At most two complete final-block evaluations, regardless of up to four
trial scales. Router and objective cost remains; speed/memory unmeasured.
a5d7ac3 tests forbidden recomputation and changed-route refusal.

f48167f: source Leech resonance is 1 minus mean of maximum normalized
cosine on 24D blocks. For winning normalized basis vector b, u=h/||h||,
gradient of negative cosine is -(b-u<u,b>)/||h|| (mean factor).
Below F.normalize eps use -b/eps; source max first-index branch at ties.
This is a piecewise local derivative/subgradient selection, not global
smoothness. Include lambda_geo times this credit before final LayerNorm
differential in route and affine proposals. CE-only test interface
retained. Full source objective replay remains decisive. Independent
authoring CPU torch float64 fixtures 6/6 PASS (three shapes, with and
without zero blocks, rtol/atol 1e-12); nonzero cases max absolute error
6.94e-18; zero-block derivatives can be O(1e11), max absolute residual
1.53e-5 within relative tolerance. Not repository regression or GPU.
1b5e732 adds actual model total-objective route and resonance regression.

dcc392e: read-only functional observer on old pinned checkpoint,
same fixed development row and objective, full coefficients vs
DC-only (mean of each relational triple, unary unchanged) and zero
residual. Record CE, accuracy, logit difference, ordered route changes
and mixture difference; restore exact model digest. No checkpoint
published and no development-based optimizer decision. One row is
not full development coverage; does not establish semantic action
or global causal benefit. Observer locks before opening chain,
requires direct script invocation for source isolation.

```sh
timeout 90s python "$NEW_CHECKOUT/scripts/x369_geometric_pinned_observer.py" functional \
  --checkout "$OLD_C3_CHECKOUT" --spec "$C3_SPEC" --run "$BLOCK_FED_RUN" \
  --step 4 --row 0 --eval-objective block --output "$NEW_FUNCTIONAL_RECEIPT"
```

### Ready to execute, not production acceptance

1. Continue existing pinned 0ed6fd2 block_federated to step5 and complete
   both fixed dev domains; then step10/20 as prior runbook. Run read-only
   phase/functional/four-owner observers on committed step4 or later,
   separate output. Use same native environment and 90s child deadline.
2. New clean current PR checkout: run test_x369_geometric_p0 with full
   diagnostics. Recheck isolated Agda module and capture existing Dust
   failures; no kernel PASS assumed. New implementation source only.
3. Use explicitly prepared warm spec from chosen own checkpoint and
   campaign prepare against actual new clean HEAD; preserve established
   working rate, sigma .001, two owners, same corpus and fixed objective
   unless separate declared branch. New source/optimizer registration.
   First four one-step chunks cover direct total-objective route,
   owner, readout and affine. Inspect route_trials and actual accepted
   coefficient delta, full_source_replay, retained_reweight_calls and
   full expert/block work counts. Native guards may refuse; preserve logs.
4. Evaluate same-domain dev, compare native cost and update quality
   against prior implementation and matched AdamW as appropriate.
   Cache/federation parity is scoped to actual checkpoint and probes.
   Do not infer learning improvement from fit acceptance or universal
   speedup from block counts. No fresh original dense prerequisite.

Remaining research: earlier-layer nonlinear credit, route-boundary
crossings, C3^2/E8, durable physical federation. No further theoretical
prerequisite for native tests of the implemented scoped paths. Actual
route acceptance, quality, memory, parity and cost are empirical.
No new GPU or kernel acceptance claimed. Earlier full regression
diagnostics still absent.


## CURRENT — 20-step native acceptance and sustained retained-geometry programme

Operator report section 57 (received Dec 1, 2026): 0ed6fd2 old
block_federated completed all 20 steps, backward_calls=0, peak allocated
VRAM reported <267 MB (not total card usage). Fixed masked development:

| Step | CE | masked exp(CE) |
| --- | ---: | ---: |
| 0 | 6.850057 | 943.9349 |
| 5 | 6.849815 | 943.7061 |
| 10 | 6.849619 | 943.5212 |
| 15 | 6.848669 | 942.6251 |
| 20 | 6.848099 | 942.0886 |

Observed monotone milestone improvement ~0.196% in masked exp(CE);
not a theorem of convergence or evidence of generalization. AR minimum
139.5768 at step10 vs initial 139.6212; no claimed final AR value.
Step4 phase audit layer10 phase norm .001, 3 nonzero centered
coordinates, DC norm 0. Four single-expert owners same-process/card
[[0],[1],[2],[3]] zero observed logits/hidden/history error and
identical refinement traces. One fixed dev-row DC-only/zero-residual
intervention CE worsened +1.4305e-6; scoped directional-phase effect,
not a full-domain or robust generalization result.

f6fd0ab native report: 26/26 regressions PASS in 5.712s.
Retained-geometry CE+resonance run first 4 steps accepted:
step1 chosen scale 1.028, objective 6.75618029 -> 6.75617981,
layer11 centered phase_nonzero=384 (not proof all individual learned
weights changed or independent directions); 4 candidate trials,
2 full expert suffix calls, 5 retained reweight calls.
Per-step compute seconds old/new: 1.582/1.183, 1.811/1.399,
2.330/1.380, 4.058/1.009. Total 9.781/4.971, observed 1.97x.
Not controlled isolation of route optimization or equal quality.
Cached 8-token block generation .287s, 27.85 tok/s, 2.46x vs full
on same probe with identical IDs and revision trace. Four-owner zero
error replicated. No native independent-process/network acceptance.
Raw receipts/binaries local; mirrored to TrueNAS per operator;
no independent raw receipt replay in authoring environment.
Agda acceptance not established by this report (no kernel PASS).
Existing 0ed6fd2 and f6fd0ab source registrations/checkpoints immutable.

### Same-learning-rule continuation beyond fixed horizons

5f19d2e/0710e01 runner and 9f6b5c9 campaign implement immutable
continuation segments. New explicit absolute horizon and chunk length,
parent registration/receipt/checkpoint SHA, full parent trace, absolute
sampler/corruption/coordinate cursor, RNG and AdamW state if applicable.
For geometric/federated, optimizer state is None; owner copies are
reconstructed as in the original process-boundary continuation.
Every original model/script byte except the two changed orchestration
files must agree; added unrelated scripts permitted. Same runtime,
training corpus/dev/tokenizer, objective, method, seed, learning rate,
sigma, prefix, rounds, owner groups and trainable parameters required.
No silent optimizer or corpus changes. Parent's original source
attested in original checkout by extend command. First new checkpoint
links to actual parent model digest; absolute trace must retain parent
prefix. Output separate directory, no old receipt mutation.
This is source-level same-rule continuation, not demonstrated
uninterrupted native bitwise equivalence. New regressions 6fdb9f2 unrun.
Full trace and repeated chain hashing still incur disk/IO cost. Prefer
4-step bounded chunks, measure actual end-to-end overhead. 1529a66
campaign progress reports committed step rate and estimate based on
observed session work including completed evals; not a guaranteed ETA.

Use f6fd0ab retained campaign as preferred existing learner. Can
continue its own fixed horizon first without these new changes, or
extend from explicit committed step4 to absolute step200 directly.
No score-based parent choice. In a NEW clean current PR checkout:

```sh
python -m unittest tests.test_x369_geometric_segments tests.test_x369_geometric_matched_observer
python -m scripts.x369_geometric_campaign extend \
  --spec "$RETAINED_SPEC" --old-checkout "$F6_CHECKOUT" \
  --parent-run "$RETAINED_RUN" --parent-step 4 \
  --source-head "$(git rev-parse HEAD)" --steps 200 --chunk-steps 4 \
  --output "$EXTENDED_SPEC_DIR"
python -m scripts.x369_geometric_campaign advance \
  --spec "$EXTENDED_SPEC_DIR/spec.json" --output "$EXTENDED_RUNS" \
  --arm block_federated --prefix 32 --rounds 4 --workers 2 \
  --sigma .001 --eval-rows 4 --chunks 5 --every 5 --timeout 90
```
The extend command prints actual parent settings; use them if different
from example. Step4 is a committed parent; substitute another committed
step if explicitly chosen for lineage, not best-dev selection.
First segment milestones 4,24,44,...,200. Repeats continue same spec and
directory; preserve all original ancestors. Actual first new chunk is
steps5–8; on timeout preserve artifacts, do not overwrite. For expanded
1024-row Agda or mixed corpus, use separately prepared warm registration
with new data identity/cursor; not same-rule continuation. Set horizon
>=1024 at batch1 for one full pass, actual memory/deadline permitting.
Prior accepted original learner and old 20-step run remain intact.

### Full-domain phase and matched inference observer

1f80b51/da0a120 adds direct-path scripts/x369_geometric_matched_observer.py.
Uses actual pinned old checkout and model, full development paired
full/DC-only/zero residual on identical corruption schedule; one shard
per bounded invocation. Token-weighted merge refuses incomplete
coverage; reports per-row signs and maximum logit discrepancy, no
heldout or optimizer decision. Model restored exactly. 84d3639 adds
aggregation regressions. Use distinct output dirs per objective and step.
Example on retained step4 with 32 dev rows and shard_rows=4 (read actual
array row count; adjust loop if different):
```sh
for start in 0 4 8 12 16 20 24 28; do
  timeout 90s python "$NEW_CHECKOUT/scripts/x369_geometric_matched_observer.py" phase-shard \
    --checkout "$F6_CHECKOUT" --spec "$RETAINED_SPEC" --run "$RETAINED_RUN" \
    --step 4 --objective block --shard-rows 4 --start "$start" --output "$PAIRED_DIR" || break
done
timeout 90s python "$NEW_CHECKOUT/scripts/x369_geometric_matched_observer.py" phase-merge \
  --checkout "$F6_CHECKOUT" --spec "$RETAINED_SPEC" --run "$RETAINED_RUN" \
  --step 4 --objective block --shard-rows 4 --output "$PAIRED_DIR"
timeout 90s python "$NEW_CHECKOUT/scripts/x369_geometric_matched_observer.py" decode \
  --checkout "$F6_CHECKOUT" --spec "$RETAINED_SPEC" --run "$RETAINED_RUN" \
  --step 4 --prompt 'Once upon a time' --max-tokens 8 --output "$MATCHED_DECODE"
```
Decode warms both cached AR/block then ABBA on same model/prompt/budget;
reports actual generated token counts (AR may stop early), times,
outputs and full-block reference ID comparison. Same checkpoint
does not mean equal-quality generations; no latency advantage
inferred until run. Full-domain paired phase effect can remain
small or reverse. No original author model training prerequisite.
Matched comparative learning via existing arms on same warm weights,
common objective-specific development domains, target counts and
compute budgets remains necessary for efficiency claims. Independent
process/CPU-GPU federation and teacher-free export later.

Native execution frontier: sustain actual retained learner, measure
same-domain learning and ablations, then compare resource costs and
expand corpus. New continuation/observer tests and native run unrun.
No CI, no new Agda kernel receipt. All changes committed.


## CURRENT — actual 384-dimensional geometry, dual score chart and observed Fisher weld (Dec 1)

Re-audited master, PR1550 current, prior PRs 1291/1217/1265/1094,
Paper9 PR1546, Leech PR5 actual current source. Do not re-invent
the existing 384/24/3/8 architecture. Canonical owners:
- Docs/LeechLILAPrimePuncturedNineJWaveMaxCut20261101.md and
  Reasoning/LeechPuncturedNineArithmeticExact,
  Leech369TrialecticWaveLearningArchitectureBidiExact,
  LeechPuncturedNineLearningBridgeExact, LeechE8PriorStrataBidiExact.
- models/trialectic_wave_prior.py actual native contiguous ordered
  triple, directed self/cyclic/reverse correlation channels.
- models/punctured_nine_wave_prior.py actual pointed non-DC F3^2
  basis, independent centre gauge, eight spatial vs eight dual modes.
- X369PuncturedPairRouteConsumerExact, X369CompositeR4FeatureMetricExact,
  X369R4SharedScoreConsumerWeldExact, prior exact relative design rank
  owner scripts/x369_route_capacity_exact.py.
- Master docs/tetragonal_b4_a2_t9_t18_crosspollination.md and
  scripts/tetragonal_b4_a2_trialectic_bridge_audit.py. Classical B4
  signed permutations and actual D4h = W(B2) x W(A1) subgroup.
  Matching 384 labels is not a neural action identification.
Original Leech-LILA Kornienko; DASHI geometry and classical mathematical
owners retained. No ESD changes. No inference of semantic face from sign.

384 = 16*24 = 16*8*3 = 8*48. Native contiguous triad layout is
[block,site,channel], while the original puncture owner consumes
contiguous eight-position lanes. Explicit transpose [block,channel,site]
is a BIDI chart; do not silently substitute the old lane action for
the conjugated one. Each C3 feature triple has one DC and two phase
coordinates: 128+256, not 384 independent phase DOFs. Operator report
phase_nonzero=384 counted native centered coordinates, not independent
phase dimension. B4 coset labels D4h(16) -> B3(48) -> B4(384)
can be indexed by block/lane/site with explicit representatives;
not the same group action. An actual order3 signed permutation
fixes site projection on 96 labels and moves it on 288; native
lane cycle fixes all sites. 9 does not divide 384, hence B4 cannot
contain C3 x C3. Puncture points, Fourier characters, E8 roots and
Leech-valid actions distinct.

0660f0e/2aea023 adds scripts/x369_route_geometry384.py:
explicit primal and contragredient dual chart; retain actual dot
product exactly over reals. Pointed Fourier F=B[1:] is not orthogonal:
FF^T=I-J/9; (I+J/4)F is orthogonal, since J^2=8J.
Use this metric-corrected 3x8 chart for solver only; do not assert
that the translation action is unchanged after metric correction.
Native trust radius retained, no dropped DC/phase/frequency mode.
For actual selected top2 score differences D_i=phi1-phi2 and
s_i=w1*w2, selected distribution Fisher = D^T diag(s) D.
Rank <= min(number of observed rows,384); actual finite rank and
future sufficiency not certified. The common unary gauge is removed.
This is not the full language objective Hessian. CE+resonance
credit remains actual source-derived. Matrix-free native damped
CG in corrected chart, diagonal preconditioning, max 32 iterations;
reopen and check original native residual <=2e-5 and positive
direction; no CPU fallback or invented solve acceptance. A failed
solve gives no proposal. Trust radius trials reuse retained whole
block, source route cell and independent native full replay; strictly
improving fit objective required. New optional spec route_metric
fisher384 (e7d8643/a651d86). Default source_euclidean unchanged,
including same-rule continuation of f6fd0ab via f17fa5d or later
orchestration-only source. Change metric only in explicit new warm
registration. New optimizer performance not yet measured.

49d51f3 adds native-layout, primal/dual, metric norm, synthetic
rank-deficient Fisher and actual small-model step regression.
DASHI X369Source384ChartMetricExact (cfa46b6/e96f574): index BIDI,
128+256, DC correlation, relative bilinear, top2 Fisher variance,
constant-axis metric coefficients. Reuses existing signed triad
and pair scaled inverses. DASHI check_x369_b4_384_coset_weld.py
(7533c58): explicit 384 group elements, inverse and action check.
Independent local SymPy 6 exact matrix identities + top2 polynomial
PASS; independent compact signed-permutation enumeration 384 labels,
768 inverse checks, 6144 generator-pair composition checks PASS.
These are independent checks, not execution of committed Python
regressions, native training or Agda kernel.

### Whole endpoint / remaining welds (coarse then fine)

G0 native language, warm checkpoint, source C3 route, no-AD
block objective, same-card four-owner execution: accepted by prior
operator receipts. G1 finite source geometry: explicit index/dual
metric and conditional Fisher source bodies now written. G2 observed
rank/cell: derive relative design on actual native rows, compare
metric solve admission, accepted coefficient displacement and same
domain dev/compute; do not infer future nullspace from finite design.
G3 earlier hidden layers: retained prefix and suffix source owner,
Dust finite covariance, C3 directed displacement and fixed-route
selected-history credit already exist. Remaining exact weld is
downstream consumer credit through nonlinear suffix and history
recurrence; fixed-route contraction at final layer is not a theorem
for arbitrary earlier-layer nonlinear paths. Need local JVP/adjoint
contraction or bounded row-space forward probes plus full replay,
route-boundary crossing with explicit recomputation, embeddings/
positions and efficient whole-network update. G4 C3²: existing
puncture Fourier and pair dot/wedge inverse, same-width residual
transplant; retain current learned C3 and centre/site action types,
new residual starts zero, compare actual source logits/history,
not replace old prior by equal count. G5 E8/Leech: existing rank8
root enumeration, shared-history owner and Leech move certificates;
explicit chart/source action and carry, future consumer parity.
Do not conflate E8 root action with punctured F3². G6 B4/typed
hyperfabric: finite label BIDI now constructed, actual commuting
action and consumer-compatible chart only where proved; incompatible
unchanged action refuted above. G7 distributed refinement: existing
selected executor and revision/finite block owners; same-card parity
accepted, independent-process concurrent proposal join/commit and
heterogeneous CPU/GPU transport still unpaid, no WAN claim.
G8 sustained learning: same-rule continuation and full-dev paired
observer from previous tranche; actual expanded corpus/holdout
discipline and matched learning/time/VRAM original/AdamW still
empirical. G9 formal: kernel check exact modules and Dust failures
with actual diagnostics, no promotion from finite checks.

### Execution boundary

Existing accepted retained learner can continue from f17fa5d using
previous continuation commands; no need to change its optimizer
contract. For new geometry branch, use actual chosen warm donor spec
with campaign prepare --route-metric fisher384 (new output, actual
clean source head), then block_federated, 2 owners, 32 prefix, 4
rounds, .001 radius, established learning rate, 1-step chunks initially.
Run python -m unittest tests.test_x369_route_geometry384 and existing
geometric suite first. Compare first-step metric_solve, observed
rows/rank upper bound, native residual, actual source replay and
coefficient delta; failure is explicit refusal. Then sustained same
domain learning and matched cost; do not restart accepted branch or
gate it on B4/E8/math. Use 90s native children, no CI. No new
native/kernel acceptance; all source bodies committed.


## CURRENT — positive zero-mode / first-Tits / E8 / B4 action weld (Dec 1)

User requested the actual commuting maps, not just cardinality no-gos.
Original owners reopened: FiniteThreeCycleTorusExact,
IITCubeFirstTitsSL3TranslationIntersectionExact (row/column order3
determinant-one cycles), Ternary27FirstTitsAlbertExact (sector,row,column),
X369OriginalSignedSiteOrderBidiExact, X369OriginalTorusGroupLawExact,
X369OriginalTorusSpectralBasisExact, X369OriginalPointedEightSlotBidiExact,
C3FourierConjugationExact, Monster3BZeroZetaSquaredC3SeparationExact,
ExceptionalE8Order3ZetaPhaseExact, exceptional_e8_order3_quotient.py,
ZetaIrrationalFibreCommutingSquareBidiExact and the original B4 audit.
Original authors: Kornienko Leech-LILA; Terras finite Fourier, classical
Weyl group and first-Tits algebra; DASHI source proofs retain their owners.
No analytic zeta, Monster or Leech-lattice glue identification claimed.

### Positive construction (corrects the overly restrictive 384 interpretation)

384 = 16*3*(9-1) is a linear nonconstant-mode space, NOT a translation
closed 384-point regular group orbit. Complete to 16*27 = 432 by retaining
48 independent DC values. This is 16 first-Tits three-sector matrices,
with each sector a 3x3 original torus. Sector cycle is native rotate3;
row and column translations are original two C3 factors, with 27-element
combined group. All commute. 128 channel DC coordinates of the previous
triad chart are NOT the missing 48 spatial DC modes. Both can coexist.
Scalar zero, exponent-zero character 1, zero amplitude, missing spatial
origin and retained DC are distinct. Arbitrary completed fields retain
48 independent means; original 384-vector alone is embedded with a
declared zero-mean gauge, not a claim about unknown physical amplitudes.
Pointed spatial centre c is not the mean; under a translate it changes,
while DC stays fixed. For pullback f(x+t), offsets d'=d(x+t)-d(t),
centre c'=c+d(t). Python full_sheet_translate uses f(x-t), i.e. opposite
displacement convention. Same source indexing, no hidden sign swap.

Leech model owner models/x369_completed_torus_e8.py f120178/cce769a/
05cfa31: actual original source 9-site order, four Fourier pairs,
primal completed/pointed maps with inverse, metric-corrected native
384 chart (prior solver chart), E8 orthonormal frame, actual root
reflection products, 432 completion BIDI and native C3^3 action.
For each nonzero frequency pair k=(1,0),(0,1),(1,1),(1,-1), choose
one of four mutually orthogonal E8 A2 root planes (actual roots from
existing e8_roots, doubled integer tuples in A2_ROOT_PAIRS).
For roots a,b, ||a||²=||b||²=2, a·b=-1, use orthonormal columns
a/sqrt2, (a+2b)/sqrt6. W_k = S_a S_b is +120 degrees; W(t) =
product_k W_k^(k·t mod3). This is an actual faithful C3² subgroup of
W(E8), not a mere dimension match. Nonidentity t has one fixed A2
plane and rotates three: trace=-1, real fixed dimension 2, no common
fixed subspace over all t. On 48 lanes trace=-48. Thus no permutation
matrix on 384 labels can represent those same nonidentity torus
operators (permutation trace nonnegative); the 432 completed site
representation has trace zero for nontrivial spatial translation.
The 48 trivial representations omitted explain the negative trace.
B4 cannot contain C3²; that is irrelevant to this linear Weyl action.

Commuting squares: full translation P_t B=B R_t (B=9x8 real Fourier
basis); E8 W_t U=U R_t (U=8x8 actual A2 frame); native metric chart
Q with inverse and complete_native/reopen_native_completed (include
three independent spatial sector means per block). Native source
sector cycle commutes with spatial torus action. All four oriented
pair dot/wedge/energy consumers invariant under simultaneous shifts.
Actual original E8 root invariant consumer also invariant under
these Weyl actions. Actual source linear scores transport BOTH
covector and feature through orthogonal chart. Actual recurrent
selected expert consumer reopened via transported_source_step:
full source activation/history, source route IDs, signs, mixture,
output and next history; no quotient payload substituted. Numerical
source parity must be measured; a conjugated arbitrary network is
not thereby equivariant under W_t. Existing C2/C3 residual is not
silently replaced or claimed torus invariant. New invariant feature
residual and its training would require explicitly zero-initialized
source extension and actual native parity, separate new registration.

B4 positive repair: original coset chart preserves group structure
but mismatches old site projection; cyclic_native_codec in DASHI
scripts/check_x369_b4_384_coset_weld.py (732948e) uses 128 free
left-R orbits and indexes phase by R^{-c}. Native pullback c->c+1
now exactly matches left regular R pullback. Both inverse maps
explicit; old site labels NOT claimed unchanged. All B4 regular
actions can be transported on this chart, selected C3 generator
commutes with torus via native sector action; arbitrary B4 elements
not claimed to commute. Do not conflate this representation with
four-dimensional B4 reflection representation or E8 root action.

Formal owner DASHI/Cognition/PNF/X369CompletedTorusZeroZetaWeldExact.agda
77c92a8/37ebc99: actual source torus <-> first-Tits slot at fixed sector
BIDI, row/column and sector squares, sector cube and commuting laws,
actual original character StageCommutingSquare, scalar zero != phase0,
moving-centre integer regauge, A2 integer-coordinate order3, norm,
dot/area and torus action composition. Source written; Agda kernel
unrun. Actual radical matrices/root membership checked independently
on CPU (not claimed Agda proof of arbitrary E8 root lattice gluing).

Executed independent local exact SymPy audit:
Fourier B^T B=I, BB^T=I-J/9, corrected Q orthogonal, A2 frame U
orthogonal; 9/9 Fourier and 9/9 E8 matrix intertwining identities;
2160/2160 root images, 81/81 compositions, 9 distinct matrices.
Independent integer signed-permutation B4 orbit audit 384 labels,
768 inverse checks and 384 generator commuting squares. Separate
float64 independent 432 completion fixture two roundtrips and 27/27
combined action squares max abs 6.22e-15. These are local independent
checks, not execution of committed source. Reproducible exact script
scripts/certify_x369_completed_torus_e8.py 9b1f630 consumes actual
source root enumeration and frequency/site order. Runtime regressions
tests/test_x369_completed_torus_e8.py 7164042/20fa8f4 cover all actions,
zero/DC non-descent, score and selected history source conjugacy,
actual original E8 consumer, full 432 BIDI. Repository suite, actual
trained checkpoint and native performance remain unrun here.

### Validation / next actual consumer weld

Keep previously accepted native learner and continuation intact.
In new clean checkout run:
  timeout 90s python -m scripts.certify_x369_completed_torus_e8
  timeout 90s python -m unittest tests.test_x369_completed_torus_e8
In DASHI exact-head checkout run:
  timeout 90s python scripts/check_x369_b4_384_coset_weld.py
  selected Agda 2.9 checker on X369CompletedTorusZeroZetaWeldExact
(use existing local check wrapper; no CI). Resolve actual kernel errors
before promotion. Native audit can be run on gfx803 with
audit(device="cuda:0",dtype=torch.float32) and source_consumer_probe
on pinned model state; compare actual finite precision residuals,
route IDs and signs without changing checkpoint. The positive group
and chart identities do not require learning experiments to discover.
Remaining empirical gates: actual checkpoint transport parity,
zero-residual C3²/E8 additive router feature integration and matched
learning benefit. Remaining mathematical gates: arbitrary learned
operator action equivariance, E8-to-Leech glue, other B4 generators
versus torus, formal root-matrix lift and kernel. No need to run new
learning before these source/regression checks, no change to prior
fisher384 or existing continuous run.


## CURRENT — binary outer 369 hyperfabric and additive source learning (Dec 1)

User: apply the actual base-2 hyperfabric to the OUTER sixteen
T27 blocks. Reopened Base369BinaryTernaryRefinement, original
BinaryBalancedTernarySubcarrierExact / BalancedTritBitFibre,
Base369ZeroFibre, IndexedCubeMaskSignInstanceExact and generic
GovernedIndexedResidualCubeExact, #1291 roadmap (head c68b44f),
original Subset4 Boolean four-cube and Walsh character/inversion
owners. YM files unchanged, their finite algebra reused only.
Original Leech-LILA Kornienko, classical Boolean Fourier O'Donnell,
original DASHI owners preserved. No physical Wilson analogy promoted.

Completed address carrier (C2)^4 x (C3)^3, N(4,3)=432.
Native vector is R^16 tensor (R^3 tensor nonconstant spatial R^8),
dimension 384. This is not a regular 384-point permutation action
of all seven axes. Outer binary actions XOR block IDs; inner
sector/row/column actions commute. Retain 48 arbitrary spatial
means for full completion. Outer Walsh constant sector is 24D,
not the missing spatial DC; remaining 15x24=360. Walsh degree
counts 1,4,6,4,1 times 24, no spectral degree dropped. Outer
signed faces use -1/+1 fixed endpoints and free axis typed as 0,
not absent or scalar-zero block. 81 faces, dimensions 0..4 counts
16,32,24,8,1. Binary refinement produces both children; face
split retains exact complementary blocks. Binary coarsening retains
signed detail, reconstructs both children. Time/history/authority
indices remain separate, not identified with one of four spatial
binary index bits.

Positive B4 correction: actual W(B4) = diagonal sign C2^4
semidirect S4, not the prior nonabelian D4h subgroup of order16.
B4 label code g = D(s) P_i R^c, eight right-C3 orbits of the 24
permutation matrices; state bits embed false -> -1, true -> +1.
Left diagonal toggle mask acts as b xor mask, right R multiplication
increments c; both commute (left/right regular actions). This
identifies the actual B4 sign subgroup AND native sector cycle on
the same 384 labels, preserving site i for these actions. Other
B4 elements do not automatically commute with the torus. S4
permutation labels are not the spatial nine-site torus. Implemented
in existing DASHI check_x369_b4_384_coset_weld.py (8c16e18).
Independent local integer enumeration: 768 inverse, 6144 outer
sign, 384 right-cycle, 6144 left/right commute checks PASS.

models/x369_binary_hyperfabric.py d8ea03b/f73aff3: exact face
codec, binary pair coarse/detail, orthogonal four-stage Walsh
butterflies, full mixed action and 432 completion, pair/E8
feature producers. Walsh degree eigenvalues of outer cube
Laplacian 0,2,4,6,8; E=sum_edges ||x_b-x_c||^2 equals sum
2*degree*sector energy. Full chart = outer Walsh tensor the
existing metric-corrected inner chart; inverse and primal/dual
score pairing preserved. Independent local NumPy integer checks:
256 Walsh matrix entries, exact H H^T=16I, 16 XOR-character
matrix squares, Laplacian eigenrelation, 81 face addresses, 108
child refinements, 216 two-axis refinement endpoint squares,
1296 face-translation squares PASS. No repo execution inferred.

7ade82a/0d9fb68/0ff59f3: optional fisher_hyperfabric route metric
solves the existing selected-relative Fisher system in the whole
mixed chart, native original residual rechecked. Full off-degree
couplings retained; degree-resolved gradient/proposal energies
recorded. Orthogonal rechart alone does not guarantee faster CG;
different diagonal preconditioning is an actual numerical choice.
No truncation or universal invariance of sampled Fisher inferred.

Actual additive source router (a634cc0/396e9e5/af28401/91bc281/
041667f/9c5fabd/f978451/906a288/5677297): optional config
moe_hyperfabric_residual = None/pair/e8, default-off legacy field.
Only missing default-off config field is newly permitted in strict
legacy load; tensor key/dtype/shape checks retained. Independent
native384 coherent C3 only. Original C2/C3 learned parameters and
feature meaning unchanged. New raw 1x384 coefficient per layer
starts exactly zero; no-grad zero branch bypasses feature work.
Pair score = actual Walsh/inner wave dot/wedge after common unary
gauge removed. E8 arm = original root invariants on same transformed
lanes, separate cost. Both invariant under simultaneous outer XOR
and spatial torus actions, not arbitrary sector-C3 component
rotation or whole learned network equivariance. Full original
activation/history retained; old route computation still runs.
Source-only router authority: worker copies omit new score weights
(2aeeab1). Warm clone admits only one new zero tensor per layer and
bitwise native AR/block logits, normalized hidden and all histories
on fixed probe. No-grad zero path exactly reuses original code.
No universal native parity claim until test. Explicit new spec
hyperfabric_residual; old source cannot silently load/train new
weights or continue same rule. For default 12 layers adds 4608
parameters. Step 3 modulo 24 uses new relative feature Fisher credit
from actual total CE+resonance final raw credit; old C3 route step1
continues (optional mixed chart). Reuse retained source boundary,
all expert score features (including unselected, for top2 guard)
computed once per site, source router cache keyed by actual incoming
x/history, cleared in finally. Retained proposal must preserve
ordered route IDs; full uncached source replay of winning update,
identical logits/objective and strict fit improvement required.
Nonconverged metric or no accepted improvement -> restore.
No backward calls in this path; actual quality/cost unmeasured.

Agda X369BinaryOuterT27HyperfabricExact 4d9ed42/d0069ca: original
Subset4 BIDI and XOR law; source mixed-depth counts, actual
outer/row/column/sector squares, instantiated six-face theorem
with binary mask/row/sector, arbitrary downstream consumer
agreement; source Walsh inversion at each original first-Tits slot,
explicit index retention. Kernel unrun. New source regression
tests/test_x369_binary_hyperfabric.py f5e7722 exercises all faces,
coarse/detail, Walsh, all 432 mixed action squares, pair/E8
consumer, old checkpoint loading, new config roundtrip and actual
small 384 model zero-residual transplant and forward-only step.
New and prior repo regressions not executed here. Independent
finite checks are not GPU or kernel receipts.

### Native handoff and remaining precise gates

Keep old accepted 0ed6fd2 / f6fd0ab native checkouts and their
registrations intact. The new actual model and learning files
change source identity, so old same-rule continuation uses its
previous orchestration-only checkout; do NOT extend it on this
new head under same-rule label. New pair/E8 arms are separately
registered warm experiments from explicitly chosen own checkpoint,
prepared with existing stability warm-spec mechanism. First:
  timeout 90s python -m unittest tests.test_x369_binary_hyperfabric
  timeout 90s python -m unittest tests.test_x369_completed_torus_e8
  timeout 90s python -m unittest tests.test_x369_route_geometry384
Run old/new regression suites separately with exact diagnostics.
DASHI selected Agda 2.9 checker for
X369BinaryOuterT27HyperfabricExact and completed torus weld;
timeout 90s python scripts/check_x369_b4_384_coset_weld.py.
No CI. New source may need correction from actual diagnostics.
Prepare new campaign with --route-metric fisher_hyperfabric
--hyperfabric-residual pair --steps 20 --chunk-steps 1 and actual
new HEAD, same donor/corpus, original fixed sigma/rate/objective.
Then block_federated 4 chunks initially, inspect step1 mixed metric
residual, step3 added-score route trials and actual coefficient
delta; step0 native transplant must pass. E8 alternative separate
new registration, not simultaneous parameter addition. Native
bitwise source replay, actual comparative compute, sustained fixed
dev and retained phase utility remain empirical. Pair vs E8 are
matched in added coefficient count, not feature rank or FLOPs.
No physical cross-process federation, arbitrary learned equivariance,
Leech glue or earlier nonlinear credit closure claimed. The whole
outer and inner carrier/address/score geometry is now explicit and
integrated into actual source; continue accepted existing training
independently of new kernel/regression gates.


## CURRENT — fibre-first normalization, not integer-first carrier (Dec 1)

User correction: 16/4/27 are readouts, not primitive geometric
objects. Reopened Base369Ternary27HypervoxelFabricGeometryExact,
Base369Ternary27StratifiedFibreEverything,
Base369PeriodicTernaryTorusPathRestrictionBidiExact (path vs periodic),
NonArchimedeanDyadicResolutionHyperfabricBidiExact and
IndexedCubeMaskSignExact. Existing signed coordinates, typed point,
edge/face incidence, residual, refinement and history indices are
primary. Outer endpoint carrier is a product of signed binary fibres;
zero is absent from a binary endpoint but available as a distinct
signed midpoint or free-face index, not a guessed zero payload.
The fourth bit in the current native codec is a chosen sign axis;
whether it is an orientation/history/other dependent fibre requires
a specific additional consumer witness, not equality of cardinalities.

da61395 replaces the flat transform implementation with local
binary_fibre_step and binary_fibre_transform over explicit axes.
For endpoints (a,b), shared/detail = ((a+b)/2,(a-b)/2), inverse
(m+r,m-r). Repeat at each chosen axis. With normalized counting
measure this average chart preserves the mean-square metric; the
native Euclidean solver instead uses per-axis 1/sqrt(2). For
three binary axes the average factor is 1/8; for four it is 1/16,
and the orthonormal four-axis factor is 1/4. H16/4 is ONLY a
flattened readout of the repeated metric chart, not a new primitive.
Deferred scalar multiplication preserves old native four-stage
operation order. Retain full shared/detail branches (no projection
of the residual). Do not identify zero frequency with scalar zero,
physical midpoint, wildcard, or omitted coefficient.
The inner T27 fibre remains signed trit coordinates and original
completion; 384/432 are native tensor counts, not global hyperfabric
dimensions or an assertion of learned equivariance. More general
dependent fibres require local incidence/transport rather than a
global tensor product.

11979df adds depth1..6 average/metric inverse and legacy readout
regressions. Independent CPU reference comparison 8/8 bitwise
old/new for FP32/64 four layouts, 6/6 average exact roundtrips.
Committed suite and native GPU unrun. Existing pinned learning
registrations unchanged; use old head for same-rule continuation.


## CURRENT — ternary-primary binary observation and signed residual (Dec 1)

User correction: binary forgets ternary sign. The preceding local binary
butterfly remains a valid endpoint harmonic chart, NOT the foundational
carrier or the binary quotient. Reopened actual master owners:
BalancedTritBitFibre, TriadicMaskSignFactorization,
BalancedTernaryC2C3DihedralCodecBridgeExact.binarySupportForgetsOnlyOrientation,
BalancedTernaryQutritBasisBridgeExact (0 -> + -> - -> 0),
ZetaIrrationalFibreCommutingSquareBidiExact.StageCommutingSquare,
C3CyclotomicAmplitudeAlgebraExact (Washington 1997),
Monster3BZeroZetaSquaredC3SeparationExact,
OrientedZeroWaveTransitionExact, ConsumerDescentMinimalObserverExact,
RHHyperfabricNSDyadicSelectedConsumerNonDescentExact.
Actual PR1550 original X369InputIndexedFutureConsumerExact,
X369IndexedRecurrentResidualWeldExact, X369OriginalSourceMinimalConsumerResidualExact,
X369NativeSignedSupportRetainedExact (SLR evidence owner, not neural value),
X369FullNativeE8LeechPriorWeldExact and X369PantsFullFabricSourceWeldExact
reopened. PR1291 c68b44f original indexed cube roadmap confirms sign/zero,
history, source and apartness distinctions; PR1217 head 09166d57 checked,
no claim of exhaustive branch search. Original Leech-LILA Kornienko;
existing DASHI/JMD owners retained, no ESD edits.

### Primary carrier and exact reverse construction

For a source signed coordinate t in {-1,0,+1}, q(t)=|t| is the
binary occupancy observation. T is dependent sum of q=0 (no sign)
and q=1 (one of two orientations). Arbitrary word support determines
where sign residuals are present; no sign bit guessed on zero.
The q=1 endpoint action is C2, while the ORIGINAL ternary successor
C3 does NOT descend to support. Negative and positive have equal
support but advance respectively to zero and negative. Thus even
the next coarse readout separates them. Under precisely the original
successor, two consecutive observations (0,1),(1,0),(1,1) reopen
0,-,+; (0,0) is impossible. This is a reverse-solve temporal residual,
not an inferred law of arbitrary learned recurrence.

Selected finite cyclotomic LABEL chart - -> zeta^2, 0 -> scalar 0,
+ -> zeta. Conjugation transports antipode. Trace gives -support:
Tr(zeta)=Tr(zeta^2)=-1; Tr(0)=0. This is not a scalar-field
isomorphism, phase0 (unity) is not scalar zero. Continuous amplitudes
retain their real-valued magnitude and oriented residual; typed
oriented zero / cancellation / unavailable history remain separate.
No sign quantization of learned activations. No assumption of
decidable constructive-real zero from finite trits.

At outer native depth four there are 16 support masks AND 16 signed
corners, but the latter ALL lie over the same all-occupied support
mask. Full signed outer address atlas has 81 positions, 16 observed
native endpoint payloads in the current chosen corner chart.
Combining with inner completed T27 gives 2187 possible full signed
outer/inner addresses, not a 2187-width network or new observed field.
Current 432 completion means only the 16 corner sheets completed
with independent spatial means. The other 65 outer addresses are
unobserved; do not fill them with zeros or conflate them with
free-face indices. Outer sign reflection toggles occupied signs,
not binary occupancy. H16/4 remains the orthonormal storage readout
on the chosen corner chart. It is not the ternary-to-binary observer.

### Implemented runtime and proof welds

fef3022/a664d4d: models/x369_signed_fibre.py dependent packed
support/sign atlas, arbitrary depth inverse, sign reflection, actual
SSP C3 successor, declared two-read inverse, finite consumer descent
counterexamples. corner_storage refuses noncorners; no padding sign.
60e5ae9/5dfd4da: existing face consumer now uses the signed endpoint
adapter; expose actual observed native corner payload views with
exact reopen and missing-cell refusal; actual pair score explicitly
splits conjugation-even dot and conjugation-odd wedge, retains both
and rejoins original storage order. Spatial conjugation lifts through
actual hyper_chart/reopen; actual pair feature comparison tests
unchanged dot and reversed wedge. This is not an E8 invariance claim
under arbitrary conjugation and not learned-network equivariance.
Original C2/C3 weights and route selection/expert/history execution
remain authoritative. Federation source already owns scores, workers
own selected FFN/transition and retain full original history. No
binary-only history transmission authorized. In particular same
binary mask is not a licence to merge revision/owner states.

f4f5d6f/2aff63b: actual pair forward-only learner now attempts signed
observed-row dual Fisher solve. Reuse existing native matrix-free CG
with same ridge, no dense inverse / CPU fallback. For relative
features D=[D_even,D_oriented] (interleaved in native layout),
w=w1*w2, contrast=v1-v2, exact-real g=D^T diag(w) contrast.
A=diag(sqrt(w))D, b=diag(sqrt(w))contrast. Solve
(AA^T+ridge I)y=b, delta=A^T y. Identity
(A^T A+ridge I)A^T=A^T(AA^T+ridge I) verifies the reduction.
All sign and cross-sector contributions retained; no abs(D),
rank truncation or equality of learned features inferred. Try
only when rows<width and actual source gradient agrees with
row credit to tolerance. Check reconstructed original native system
residual and positive direction. If RHS/residual fails, explicit
full signed primal CG fallback; if that fails no accepted proposal.
Actual source full winning replay and objective guard unchanged.
Receipt includes observed even/odd relative score norms, coarse-only
score error and cross-Fisher norm, and dual attempt/fallback reason.
These are not full-network loss or a future-sufficiency certificate.
New source solver and operation order require new warm registration,
not same-rule continuation of prior head.

DASHI X369TernarySupportOrientationConsumerExact 1f884e3/3003bb4/
e467ca7/3231587: instantiate original support/sign BIDI, generic
zeta commuting squares on actual support, C2, C3 and cyclotomic trace;
actual sign and next-support non-descent witnesses; existing
input-indexed all-future-word descent for the exact retained fibre,
two-read reverse, recursive word BIDI, sign-corner support theorem.
97be797 attaches to actual Subset4 chart in X369BinaryOuterT27HyperfabricExact:
all native endpoint addresses have identical occupied support.
No duplicate quotient or new hyperfabric ontology. Kernel unrun.
3398769/bf2a1cb test source atlas, C2/C3/dihedral, future and
two-read reverse, unknown midpoint refusal, actual pair consumer
orientation and full/dual solve. Independent local Python/SymPy:
2186 inverse checks (depth 0..6), 18045 action identities,
127 corner readouts, 127 support fibres, 1093 two-read word inverses,
6 cyclotomic trace/conjugation, 2 dot/wedge symbolic identities and
24 exact rational primal/dual systems PASS. These are independently
written finite fixtures, NOT execution of committed repository tests,
native training or Agda kernel. No CI.

### Whole endpoint audit / next proof and implementation cuts

P0 retain earlier accepted f6fd0ab run and continue on its own pinned
source. Do not gate ordinary network usability on mathematical research.
P1 discrete geometry: exact source-written ternary/support/sign/
temporal reverse and outer corner chart; new kernel and source tests
still unpaid. For arbitrary dependent fields use existing
TypedHyperfabricCore / H07 face and original pants stalk/provenance
owners, not a global tensor product or guessed midpoint payload.
P2 real neural carrier: existing C3²/first-Tits/E8 A2 explicit
coordinate/action BIDI and original FullNativeE8LeechPriorWeld;
remaining exact source actions on learned finite-precision histories
and arbitrary Weyl image membership distinct; no lattice gluing
promotion. Actual source even/odd pair consumer now constructed.
E8-specific signed/phase observer must be derived from its actual
root consumer, not projected from dot/wedge. Zero/cancellation
metadata necessary only where actual future consumer distinguishes it.
P3 forward-only credit: final layer total CE+resonance, retained
whole-block and signed dual metric bodies available. Remaining
earlier-layer nonlinear/history credit through actual suffix and
route changes: reuse original input-indexed FutureWeld, Dust and
actual selected source replay; need source derivative or verified
bounded forward perturbation transport, not a universal shortcut
from sign support. Embedding and attention parameter consumers
must retain their original residual. Source operator access and
native cost/acceptance empirical.
P4 recurrence/compression/federation: original IndexedRecurrentResidual,
OriginalSourceMinimalConsumerResidual, six-face and heterogeneous
pants owners already provide exact abstract future conditions;
pay actual source readout and transition squares per input/revision,
or separating witnesses. Full source histories currently retained,
no compressed quotient is claimed. Independent-process transaction
with source revision/owner identity, ordered unweighted payload
rejoin and fail-closed missing/changed histories still to implement;
same-card four-owner earlier receipt only. CPU/GPU transport requires
actual numerical parity policy, not support equality.
P5 evidence: same-rule segment continuation and full-dev matched
phase observers already written. Sustained expanded/mixed corpus
learning, matched original/AdamW cost and quality, native E8 and
pair optimizer admission, and formal kernels unrun. No new
native result or universal future/semantic adequacy claimed.

Native handoff after this cut: in clean new head run
  timeout 90s python -m unittest tests.test_x369_signed_fibre
  timeout 90s python -m unittest tests.test_x369_binary_hyperfabric
  timeout 90s python -m unittest tests.test_x369_completed_torus_e8
  timeout 90s python -m unittest tests.test_x369_route_geometry384
Then original geometric suite; selected local Agda checker for
X369TernarySupportOrientationConsumerExact and its outer consumer.
Keep all existing source-pinned runs separate. New pair warm
campaign uses previous explicit pair/fisher_hyperfabric settings,
inspect actual step3 metric_solve.solver/dual_attempt,
orientation_observation and full source replay; no speed claim
from reduced dimensions. Native execution only after regressions;
do not restart historical dense training. No binary-only lossy
mode enabled.


## Dec 1 — earlier-layer signed source replay (P3/W2)
Reuse the final-layer metric owner and complete prefix/suffix. Capture
actual selected signed relative rows; alternate normalized row probes
and native coefficient probes to retain the complement. Both signed
proposals recompute the entire affected nonlinear/recurrent suffix,
including route changes. Fresh full-model objective, CE and token count
must exactly match suffix baseline and winning proposal; strict fit
improvement or restore. No backward, rank truncation, second transform
or stale cache. Absolute schedule visits every layer late-to-early,
single-layer slot reachable. Final layer still uses existing Fisher.
New warm registration required; pinned runs untouched. This is
objective replay, not bitwise full-state parity or full-gradient credit.
Added source test for AR/block replay, parameter isolation and schedule;
unrun. Extra full source forwards have a cost, no speed claim. E8 root
orientation, embedding/position credit, independent-process transaction
and sustained matched native quality/cost remain open. Attribution unchanged.


## Dec 1 — root-specific orientation and endpoint credit
Actual E8 A2 conjugation is -I times four mutually orthogonal root
reflections, transported via existing native Walsh/torus/A2 chart.
Root invariant under diagonal Weyl action; fixed-input one-sided
history reflection may change the actual features/relative score.
Diagnostic on first actual final-layer source site (all experts);
explicit zero-input +/- history then fixed nonzero activation
separation under identity history, NOT a fitted transition proof.
No pair-wedge substitution, no feature layout change.
New endpoint_step covers actual observed unmasked embedding row,
position row and final-norm weight via signed native axis proposals
and full-source replay, strict fit improvement or restore. Untied
head required. Explicit signed-residual lane schedule slot 5;
no backwards or universal gradient claim. Existing source-pinned
runs immutable; separate warm registration. Source tests unrun.


## Dec 1 — independent-process source square
Reuse PR4 FAS1/JQ1/FXW1 and original selected executor, not a new wire
codec. New federation_process action: one spawned owner process across
all layers, CPU snapshot partitioned by existing Partition, FP32 exact
wire and unique per-owner authenticated sequences, model/owner digest,
layer/expert/batch and full incoming source history commitment.
The selected per-expert batch is preserved, source applies original
ordered reduction and retains inactive histories. Each actual visited
step is compared byte-for-byte to original source output, ALL histories,
ordered IDs/signs/weights; full logits/hidden/histories and cached
block revision traces also compared. Source step is admitted only
after all selected replies and replay; on failure abandon session,
no partial returned history. Worker advances session on reply and
does not own mutable histories. This is frozen inference/diagnostic,
not durable exactly-once, remote optimizer, WAN or speed claim.
Existing immutable training checkpoints remain source authority.
CPU source fixture and native action unrun. Source process + workers
co-resident, duplicated reference, no production memory claim.
Run new registered head with same args and action federation_process.


## Dec 1 — typed native stalks and schedule reconciliation
Use a typed NativeFace incidence wrapper, not a midpoint-as-face
interpretation. restrict_native_stalks retains actual signed corner
payloads, index, face membership and disjoint complement; reopening
requires all native corner payloads and same index. Views require
immutable caller source; no new observed midpoint or learned DC.
Shared period max(8,2L) for hyperfabric slot3 and endpoint slot5
eliminates collisions at small layer counts. Independent local exact
checks: 240 E8 root images/240 reflection involutions, 2 A2 symbolic
norm/dot identities and 6240 schedule visits across 1..64 layers,
three cycles, no endpoint collisions. These are NOT committed suite
or native GPU runs. Tests source-written; existing pinned registrations
unchanged. No universal learned symmetry or all-input compression claim.


Process authority refinement: bind actual nonpersistent history cap,
temperature and selection mode in addition to model tensors/config.
Worker snapshot hash includes its executor contract. Authenticated
request/response additionally retain the source per-layer site ordinal,
full history commitment with shape, and exact ordered row/slot digest.
Unmodified source routing required; before/after full source revision
compared. CPU negative regression changes cap without changing tensor
digest. Still a frozen session, not durable distributed parameter commit.


Endpoint completion correction: final norm bias included as fourth
endpoint family; entirely masked input admits an explicit no-op
embedding receipt rather than stopping a legitimate block campaign.
Actual E8 diagnostic now uses the last visited site (all experts),
labels whether history is nonzero, rather than relying on initial
zero-history features. Test source-written, unrun.


## Dec 1 — stateless remote owner parameter proposal / source commit
New explicit --method process_federated, one-step chunks REQUIRED.
Actual source captures active selected experts through original
suffix; chooses owned tensor and coordinate; separate process
computes +/- native signed proposals on its declared device.
FAS1 authenticated parent revision, layer/expert/owner/step/tensor,
shape, exact parent bytes and proposal digests. Source verifies
the declared signed geometry bytewise, replays actual nonlinear
suffix and full winning forward, strict fit improvement or restores.
Worker never commits model/history/optimizer. Outer existing
registration lock, atomic checkpoint, verified reopen and exclusive
receipt chain are sole publication authority. One-step chunk
ensures each proposed update has its own checkpoint transaction.
Missing receipt with checkpoint is already an explicit orphan
refusal, never fabricated ACK; replay/restart begins from a
committed source checkpoint or refuses. New spawned process per
proposal, not persistent remote training, no distributed optimizer
or WAN claim. Owner computes direction, source computes objective;
this is not a throughput optimization. New registration on exact
new source, same donor/corpus. CPU regression and native path
source-written/unrun; crash fault-injection and durable filesystem
acceptance still unpaid. Existing federated and accepted campaigns
unchanged on pinned heads. Use explicit train --method process_federated,
then federation_process on committed checkpoint for frozen replay.


Process-mode publication hardened: same-directory fsynced temporary
file, no-overwrite hard link, directory fsync for registration,
checkpoint and receipt; checkpoint reopened and full source config/
tensor revision compared before receipt publication. Chain links the
full before/after revision and exact accepted owner proposal; resume
rechecks full source identity. Existing modes keep their old publication
rule. Explicit orphan/no-overwrite and successful chain source tests
written, unrun. Linux filesystem contract; real fault injection and
hardware durability still empirical.


## Dec 1 — adaptive signed subspace and full active-family coverage
Reuses actual prefix/suffix, signed relative features, Fisher final
layer and native coordinate/direction owners. New explicit method
adaptive: slot3 earlier route uses native complement plus at most
two signed observed rows; double orthogonalization, finite signed
secants, curvature-scaled joint direction and bounded two radii.
Only actual fit suffix values select candidate; full original forward
objective/CE/count must match winning replay and strictly improve or
rollback. No derivative, globally optimal direction, fixed route cell
or speed claim. Slot7 cycles all active parameter families, including
nonblock and rank>2, then advances native coordinate, no excluded
rank. Finite family coverage not convergence; actual coordinate
coverage measured by receipt. Final layer retains original Fisher.
Campaign supports ar_adaptive/block_adaptive and process_federated
optional arms, split objective at first underscore. Separate warm
registration; old pinned runs immutable. New regressions unrun.


## Dec 1 — full recurrent replay, retained action and exact wire compression
Recovered PR5 audit_x369_actual_leech_neural_action (original
Conway lift receipt, dyadic orthogonal matrix, XOR residual, raw
action defect) and PR4 JQ1 predictive full-byte codec. New
geometry_replay action on actual registered unified AR/block
network: all expert histories per visited layer/site, raw baseline
or smallest exact JQ1 raw/zlib/signed predictive packet, optional
previous decoded local same-layer archive baseline with revision
and content digest. Reopen full state byte-for-byte, original
learned step output/full history/IDs/signs/weights exact replay,
full logits/hidden/history and cached refinement trace parity.
For width384 use actual E8 A2 involution with full XOR correction,
compare raw diagonal and fixed-input action defects separately.
Optional pinned original Leech Conway lift (--leech-lift and
--leech-lift-sha256) reuses source matrix validator. No lattice
membership or learned equivariance claim; actual source may not
lie in the lattice. This is injective representation, NOT a
noninjective future quotient. Retain native DC and inactive bytes.
New federation_process_codec action uses existing lossless JQ1
selection for authenticated selected batches, reports raw/packed
request bytes and encoder time. No mutable remote baseline or
transport speed claim; compression only on trusted local pipe,
no shared attacker/secret compression context. Decoder checks
layout and size before allocation. Regression fixtures unrun.
Original training registration remains pinned; new warm source.


Adaptive schedule correction: common period max(8,2L) for slots 3,
5 and 7; the initial t%8 general slot would otherwise collide with
earlier-layer visits at some non-multiple-of-four layer counts.
Regression explicitly covers 1..64 layers, three layer cycles.
Geometry replay additionally samples first actual nonzero developed
history per layer (single-row diagnostic on same frozen source) and
tests antipodal histories under actual learned transition word
[zero, observed activation]. Candidate coarse chart is exact numeric
E8 zero-input features, not byte equality; every original edge
replayed twice with byte-exact outcome/transition comparison.
Receipts include full input/history bytes, word and field hashes.
Only equal initial chart plus a differing consumer or successor chart
is a negative witness; no collision or no difference is inconclusive.
Missing developed-history layers explicit. Unrun source fixtures.


## Dec 1 — actual native face cover gluing
Same-index face incidence ports now join on signed actual corner
addresses; exact overlapping bytes must agree, including signed zeros.
Cover must supply all sixteen corners through incident payloads;
complement cannot silently fill missing cover, and unknown ternary
interior samples are never fabricated. geometry_replay checks a
three-face cover of actual activation and full recurrent histories
at first visited site per layer. Negative source tests reject
incomplete, stale and disagreeing covers. This is concrete native
address gluing, not a proof of arbitrary learned nonproduct semantic
ports. Independent finite schedule/algebra checks on this tranche:
3 symbolic identities, 6240 visits (slots3/5/7), 65536 single-byte
XOR cancellation pairs PASS; no committed native suite or Agda run.


## Dec 1 — proof-bearing paired network decision
Donor DASHI PR1560 2ca8030, HyperfabricNetworkDecidabilityExact,
HyperfabricFiniteNetworkCertificateExact and network certificate examples.
Transfer target = distinguishing observation or successor chart on
ordered paired histories. +1 finite replayed separating word; -1
finite closed exact pair relation excluding all separation for declared
fixed alphabet; 0 retained checked edges, full pair states, parent
paths and open pair/control frontier. No coarse-key repeat admitted
as fine-state cycle. New x369_future_pair_decision uses original
future realization JSON pack/unpack, independent source edge replay
and strict closed-set verification. New registered future_decision
action captures actual developed history per layer, source revision,
site and row, checks unchanged full rollout, then tests antipodal
pair on zero/observed/negative activation controls. Each edge uses
the original single-row recurrent source twice; verification
replays independently. Exact numeric E8 zero-input chart canonicalizes
zero only there; raw history and consumer preserve signed bytes.
Noncollision and unvisited layers explicit; no global history codec
admitted by one pair or finite alphabet. Discovery budget does not
bound verification or individual source calls; use existing hard
90s subprocess wrapper. New source regression fixtures unrun.
P0 training stays independent, no new training semantics or CI.


Pair decision continuation: --future-resume FILE plus pinned
--future-resume-sha256 digest. Same registration/step, full source
revision, captured layer/site/row, activation and initial signed
history bytes required. Prior edges independently replayed before
extension; ordered BFS cursor reconstructed from verified edge count;
new budget counts new edges, no omitted pair/control incidence.
Terminal prior results reverified; time-deferred prior receipts
retained without promotion. Fresh exclusive output linked to parent
SHA. This is resumable finite evidence, not a complete decision
procedure; old verification cost remains explicitly outside discovery
budget. Independent exhaustive finite-model check (not repository
execution): all 3072 same-chart ordered seeds across all two-state,
two-control transition/output tables and binary charts, eight edge
budgets each = 24576 checks; 5888 separator, 12256 closed, 6432
unresolved cases; no false positive/negative against exhaustive
words through pair-state bound, none unresolved at full edge bound.
Source regression tests, GPU and kernel unrun.


## Dec 1 — refocus on actual unified learning (P0)
User direction: decidability is inspiration, NOT the organising
programme. Existing future_decision remains optional read-only
diagnostic; no new gate, no new reasoning model. Prioritise native
learning, fit/dev CE, AR perplexity, generation, masked completion,
memory/time/token, stable resume. Geometry is the actual signed
network/optimizer, not a search procedure attached to it.
Adaptive learner now captures the original block input and signed
relative rows during ONE actual full-source baseline forward;
eliminates independently recomputed prefix and duplicate baseline
suffix. Every candidate still evaluates its complete affected
nonlinear suffix; if shared tensor aliases exist use full source
instead. Winning candidate still requires independent full-source
objective/CE/count equality and strict improvement or rollback.
The baseline is the original source itself, not a predicted loss.
Receipts count full forwards and actual trial suffix blocks. Exact
prefix/suffix regression written, not executed. Adaptive-only fixed
8-step cadence (slots3/5/7) visits every layer in 8L steps instead
of L*max(8,2L); other methods unchanged, pinned prior runs immutable.
New explicit warm registration on this head. Reuse existing
matched campaign, native gfx803, <=90s chunk wrapper and existing
dev/generation owners. Do not block this training on global future
quotient, lattice membership, kernel or WAN. Those research
claims remain separately scoped. No speed/quality measurement yet.


## Dec 1 — whole-system operational stalk weld
User direction: geometry-forward, whole first then fine; #1560 is
donor, not separate neural dependency. Rechecked Leech #5 1d5cd92,
#4 7a94a79; DASHI #1550 36b350d8, #1560 7390f743, #1094
f883fdb, #1095 4498b98, #1265 b765776, #1291 c68b44f. Existing
HistoryOrbitMoE source and selected owner duplicated the same
orientation/expert/transition arithmetic. Extracted actual
local_transport as common execution port (not a new observer).
Normal step and selected owner now consume same operator; source
still owns route, weight reduction in expert ID order, inactive
history. Activation, history, orientation, output and successor
are separate typed roles. No new parameter/state_dict, no zero
shortcut or altered floating reduction, no performance claim.
Native/source and selected-port byte parity regression written.
Whole remaining path: independent paired/interaction target
training on this same model, exact context transport and local
guarded reuse (only when actual bytes/consumer squares pay it),
variable-depth history support (not an arbitrary fixed-width
network universality assertion), matched training and generation.
No new P0 decision gate. Existing pinned runs untouched.


## Dec 1 — same-network paired and independent interaction learning
New optional adaptive_paired arm, not a new model. Existing
paired_training_objective reused on two independently supplied
correct next-token targets and independently licensed action
(unknown = none, no latent sign penalty). Optional THIRD target
with distinct evidence ref and its own prompt; not reconstructed
from pair observations. Native original model produces all logits
and hidden states; combine ordinary language CE/resonance and
weighted paired/interaction objective. Existing adaptive signed
proposals, strict joint objective replay and rollback; full source
trials for joint objective. Alternate paired/general slot7 visits
so ordinary geometry and all parameter families remain scheduled.
Explicit reviewed token manifest pinned to tokenizer SHA, groups,
evidence refs, prompts cannot cross declared splits; user supplies
real labels/action authority (byte checks do not establish truth).
No synthetic semantic claims, no SLR dependency or corpus ingestion
required for ordinary P0. Spec paired_training {path,sha256,weight,
geometry_weight}; manifest x369.paired.v1 with tokenizer_sha256,
cases containing id/group/split/before/after/interaction/action/
action_evidence_ref. Each member ids,target,evidence_ref. Separate
paired_eval one dev case per invocation, heldout not used. Same
AR/block campaign arms available, compare ordinary metrics plus
separate paired/interaction metrics. Fresh warm registration, no
same-rule continuation for paired asset yet. Native tests unrun.


## Dec 1 — native local contraction on real route proposals
New optional adaptive_cached matched arm, same update schedule.
During baseline capture retain actual selected expert-local port
inputs and outputs at the changed route layer only, bounded 32MiB.
No guessed arithmetic: match expert invocation, tensor shape,
dtype/device/layout and original signed bytes of both activation
and incoming history. Reuse ONLY on explicit route-weight trial
with no parameter alias; all local expert/transition/orientation
weights frozen for this trial. Different groups, signed zero,
history or input => execute original port. Source still recomputes
route selection, weighted reduction and downstream suffix.
Winning full source replay has cache removed; objective mismatch
rolls back. No cross-step cache or global quotient, no claim that
comparison cost beats recomputation. Report capture bytes,
reused/recomputed port counts, matched native time and quality.
Paired case schedule now cycles each parameter family through every
declared train case over successive family cycles; campaign evaluates
same paired development manifest on control and paired arms at
existing milestones (only when explicit manifest supplied).
Heldout remains untouched. No kernel/GPU execution or new gate.


## Dec 1 — bounded native variable-length recurrent generation
Existing KV + full expert-history cache is the owner. Added AR
decode stream / stream_reset / stream_probe with explicitly segmented
KV and positional reset, no truncation of supplied prompt tokens.
At each full attention window, reset only KV and segment position;
retain all native expert histories in stream, reset them in matched
control. Original model consumes chunks and continues one token at
a time; logical clock, source chunk lengths, complete prompt and
generated path, reset indices retained. No assertion of unlimited
attention or equivalence to hypothetical unbounded full prefix.
This is a new inference policy, not a newly trained long-context
model. Need measured retained-vs-reset quality, and training across
real segment boundaries if useful; no extrapolated long-context
quality or physical cost claim. Stream probe generates independent
trajectories; not teacher-forced equal-token CE comparison.
Unrun regressions: no rollover agrees with original cached
generation; multi-rollover clock and complete path.


## Dec 1 — train and evaluate actual retained memory across boundaries
New optional ar_adaptive_stream, same model and signed optimizer.
Explicit spec stream_training_window shorter than AR training row.
Segmented teacher-forced source consumes successive chunks with
actual previous expert history and fresh positional/attention
segment; count every next-token target once including boundary.
Alternate ordinary adaptive family visits with segmented objective
on slot7, strict complete original segmented replay and rollback.
Existing model/resonance objective evaluated token-weighted per
segment. New stream_eval same dev tokens, retain vs reset memory,
one row per bounded invocation, aggregate CE and perplexity.
Campaign matches both readouts across controls at existing milestones
only when the explicit stream policy is supplied. No new corpus,
no claim that retained beats reset or that training matches full
attention. Stream inference uses same explicit boundary policy
but incremental KV execution inside segment; numerical parity
between chunked teacher-forced and incremental remains empirical.
Source tests written for one-segment parity, all target coverage,
joint paired objective and absence of unknown-action penalty.


## Dec 1 — one active integrated arm
adaptive_unified (AR or block) uses the same model/checkpoint chain,
same final signed Fisher, earlier adaptive signed source trials
with scoped local reuse, dedicated endpoints and slot7 objective
rotation. Ordinary active-family traversal always present; optional
paired and segmented AR objectives each get independent absolute
family cursors when explicit assets/settings supplied. No separate
reasoning model and no requirement for a paired corpus or stream
policy for ordinary P0. Block arm does not substitute AR segmented
training for its block objective. Existing single-component arms
remain matched ablations; no claim they are distinct architectures.
Conservative parameter alias check includes shared storage, not
just object identity, before any retained boundary or cache.
First comparison: ar/block adaptive vs adaptive_unified without
optional supervision isolates the local reuse; then supply reviewed
paired corpus and explicit stream window for matched controls and
combined arm. Existing warm registration, bounded native chunks,
CE/perplexity, generation and resource receipts retained.
No old registration mutation; regression source unrun.


## Dec 1 — exact baseline-relative KV segment archive
Re-audited PR5 adeb5be, PR4 7a94a79, formal 191d71e. Reuse
JQ1 bounded decompression, signed/orbit prediction and immutable
publication rather than identifying a KV cache with selected MoE
state. New KV1 per-port raw, byte-plane, temporal XOR lag,
previous same-layout segment, signed previous and C3 permutation,
native per-head centroid (fitted from actual learned K/V, stored
explicitly; no learned predictor network claim). Smallest complete
framed packet selected; residual exact IEEE bytes, not FP subtraction.
All predictor bytes, framing, segment and receipt costs reported.
Archive all K/V, recurrent H, last logits and actual consumed
token segment and clock at rollover/final; source/registration/
checkpoint scope, immutable fsynced files, per-port and segment
digests, exact readback, periodic anchor (default 4), one previous
decoded segment in host memory. Reopen from anchor, no cross-model
baseline, no lossy state identification. New generate --decode
stream_archive --kv-archive FRESH_DIR [--kv-anchor-every 4].
Host NumPy/zlib storage work explicitly separate from native GPU
neural execution. No active attention memory or wall-time win
asserted; archive retention adds I/O and host memory. Reopened
logical bytes not original layout/allocator, actual consumer replay
remains separate. User run fixtures unrun. Correct existing
stream/paired test configurations to complete 24D attention heads.
Next: native in-window append contraction and attention-baseline
factorization with measured signed residual, exact original
consumer guard. Learned predictor trained on fit-only segments
and checked on held-out segments, with predictor storage/compute
charged, is a further step, not required for exact reopening.


## Dec 1 — reusable fit-only KV reference
New kv_fit action, original frozen registered model, first explicit
1..8 training rows, at most 32 complete segments (excluding AR
last target), native position-aligned per-layer/head K/V mean;
no dev/heldout fitting or language weights changed. Exact template
bytes in one independent fit snapshot, source/registration/step/
train IDs/window bound. Archive optionally --kv-fit FILE and
--kv-fit-sha256 DIGEST; copy snapshot once, use prefix of template
for partial segments, exact XOR residual, raw fallback. Candidate
complete framed sizes compared; report gross incremental port
packet savings versus no-fit options, subtract entire snapshot
bytes, report actual total disk cost and fit seconds. Not a learned
language parameter or global equivariance claim. This is a simple
train-fitted reference; more elaborate recurrent/C3 learned
predictors only worthwhile if amortized cost improves on this
baseline. Port index bound by hash rather than repeating whole
token sequence; aggregate decoded byte cap. Source fixtures unrun.


## Dec 1 — active native KV append contraction
Actual LeechAttention original use_cache now accepts a scoped
optional native append owner. stream_slab preallocates per-layer
K/V window, copies only new K/V into original device storage,
returns exact logical prefix views and resets logical position
at segment rollover; no reallocation for same layout. Old prefix
cat payload copy count avoided reported separately from GPU time
and peak allocation. Same original QK/softmax/V/projection; view
strides differ, FP arithmetic parity NOT assumed. stream_slab_probe
compares actual full visited logical logits, hidden, K/V and
recurrent history byte hashes from original stream and candidate,
plus generated IDs; selects original on mismatch, no timing claim
for diagnostic. Explicit stream_slab trial remains experimental
with no source parity certification; no default behavior change.
Fix prior archive regression to compare reopened continuation
against actual retained in-memory tensors, not two decoded copies.
Native test fixtures unrun. Archive remains a storage contraction,
slab is active execution contraction; no implied ability to attend
all archived segments. Next query-relative active contraction:
constant head baseline factors out of softmax in exact reals;
nonconstant K/V residuals need actual approximation/decision bounds,
source numerical replay and measured cost, not simply delta bytes.


## Dec 1 — exact archived chunk path and source consumer replay
Segment identity now retains actual ordered input chunk lengths,
not just token IDs, to avoid silently changing native GEMM shapes
on reference replay. Per-port hash binds that index. Added bounded
kv_replay action: pinned segment index+digest, same model/registration/
train/window, re-execute original segment/within-segment chunk
path from start, verify actual K/V/H/logit bytes at each boundary,
restore selected archived state on native device, compare original
next token and next step logits/hidden/KV/H including rollover.
Original reference selected on mismatch; no global native parity
claim or default execution change. Reference replay is a separate
diagnostic, at most 512 consumed tokens, not required to reopen
a compressed packet. Report exact segment digests in archive summary.
Regression source updated, unrun. Independent local NumPy/zlib
checks: 450 predictive/lag roundtrips (255750 logical words incl
signed-zero bit patterns; arbitrary binary16/32 words), 512 exact
append copy-count identities. Not actual native/model test results.


## Dec 1 — KV becomes derived: direct shared fibre and recurrent 369
Live PR5 2e5bbcc, PR4 7a94a79, formal 4f35bfc, donor #1560
672e226d rechecked. Existing actual LeechAttention q/k share fixed
numerical 24D kernel; shared head pullback and signed triad feature
owners recovered. New models/x369_fibre_attention.py:
- fibre: retain one normalized activation per historical token,
  query pulls back through actual R R^T and key projection;
  common key bias removed by real softmax gauge, value projection
  after weighted source contraction, actual attention weight sum
  multiplies value bias (including dropout). No historical K/V.
  Same real operator, not FP bit parity. 1/2 logical cache bytes
  at full D, may increase per-head arithmetic; no speed claim.
- moment369: positive finite kernel with DC, signed normalized
  first coordinates, local symmetric quadratic triad moments,
  phi=(1,u/2,Q(u)/2); ||u||<=1 so kappa>=3/4, local quadratic
  dot=sum of squared triad dots. Distinct learned consumer, not
  exact exponential softmax. Active state mass sum phi(k) and
  mixed sum phi(k) v^T, plus logical position; FP32 accumulators.
  Cached step contracts old moments directly plus current masked
  chunk; no historical token KV/activation retained. Immutable
  prefix allows independent candidate forks; reject historical
  subset masks since aggregate cannot answer them. Uncached
  training/prefill still uses local chunk attention matrix;
  incremental work independent of historical token length.
  No historical residual archive for this mode yet, segmented
  reset still explicit and not unlimited positional support.
- Config default kv, no parameter/state_dict additions; historical
  complete configs allow missing attention_mode only as default.
  New adaptive_fibre / adaptive_moment AR/block campaign arms
  explicitly warm-switch same tensors, existing unified learner
  and objectives. Fresh registration, no change to old runs.
  Existing cached AR/block/stream readers use typed state length;
  stream reports actual logical attention bytes. KV1/slab restricted
  to original KV mode. Source-written CPU regression fixtures
  for real direct parity, bias, mask, immutable cached candidate,
  moment kernel positivity and fixed state size; unrun.
Next: actual rank/baseline fit and signed residual contraction,
matched native quality/cost and original-source diagnostics.
Attribution original Kornienko, DeepSeek MLA absorption,
Katharopoulos recurrent kernel attention, DASHI signed/369 geometry.


### Cross-segment moment recurrence
Separate segment position from logical historical count. Moment
state holds normalized mass/mixed averages and independent total;
query numerator/denominator use common normalization, exact
real recurrence, avoids unbounded sums but finite precision can
still lose tiny increments. Rollover resets positional index
without clearing moments. stream_moment / stream_moment_probe
explicitly retain active attention across segment boundaries
while retaining expert history; original stream reset remains
control. Segmented AR auxiliary training for adaptive_moment
now actually carries both moment state and expert history.
Same-target development reports four policies: reset both,
retain expert only, retain moments only, retain both. No
unlimited full-softmax equivalence, no arbitrary historical
subset mask support, no learned long-context quality claim.
Tests written for independent clock and exact-real moment
rollover with fixed input activations. User runs native acceptance.


### Query-relative signed fibre contraction on original softmax
New native FibreTree keeps original fine source activations in
immutable short blocks, mean and max Euclidean residual radius,
no historical K/V. At single-token query, pulled source query
norm times block residual radius bounds score spread in reals.
Accepted block replaces repeated logits by centroid score+log(n)
and exact mean value; other blocks retain original token sites.
All original fine blocks remain reopenable; prefill/masked chunks
refine all. Output envelope uses real softmax L1 <=
min(2,exp(2 delta)-1) and original value/output norms; native
rounding NOT certified. User selects explicit score tolerance,
zero is real equality gate, default .02 trial. No default
change or guaranteed speed; vectorized score test still incurs
native reduction/synchronization and selected-site concatenation.
stream_fibre_tree on adaptive_fibre registration. fibre_assay
same frozen weights, same teacher-forced tokens, native KV/fibre/
tree/moment consumers, CE, max logit delta, top1 agreement,
logical state bytes, native elapsed/peak, actual joint key/value
Gram participation ratio (not exact rank). One fixed order,
tree diagnostic overhead charged, no performance acceptance.
This makes real coarse/fine active support contraction concrete;
fixed-size moments separate learned kernel, fine history retained
only for tree at present. Actual lower rank parameterisation and
long-range residual reopening from moment archive remain next
obligations. Source tests written, unrun.


## Dec 1 — active moments plus exact selectively reopened fine fibres
Live PR5 a4741c1, PR4 7a94a79, formal 57d18ef, #1560
347b677 rechecked. New optional registered moment_retrieval
{catalog:1..8,mix:(0,1],temperature:[.125,8]} requires explicit
stream_training_window. Existing adaptive_moment AR auxiliary
uses actual same hybrid consumer with in-memory bounded catalog;
ordinary/full row moment and separate reset/retained moment dev
controls preserved. New stream_moment_hybrid with fresh
--fine-archive directory; exact independent KV1 residual packets
of original normalized source activation (not derived historical
K/V) at completed segment and final. Per-layer source scope,
logical start/end, SHA, byte readback and immutable receipt.
Keep only bounded recent segment centroid catalog on device,
plus pending current segment. Per query/head choose maximum
pulled centroid score, reopen union of selected fine segments
and compute original-softmax attention over selected segment
directly in source coordinates. Convex blend with recurrent
moment value, no subtractive mass cancellation. Distinct hybrid
kernel, not exact original softmax or exact base moment; mix
and temperature declared, no learned selector claim. All
archived older fibres remain independently reopenable on disk
but automatic lookup is restricted to recent catalog, no global
search. Training uses same policy but bounded memory, no disk.
No native speed claim (synchronous host codec and per-segment
retrieval may dominate); report archive bytes, retrieved queries,
reopens and bounded resident/working payload separately from
moment state. New hybrid CE on same dev targets. Source regression
disk vs memory same policy, archive reopen, coverage written,
unrun. Fine archive not a whole-model checkpoint, no resume or
historical original-source replay claim. No new neural weights.


### Pre-run kernel contrast and bounded hot-fibre reuse
Add default-compatible moment_feature ("369" or "signed2").
Compact signed2 chart: DC sqrt(1/32), sign-separated squared
coordinates normalized to unit ball; positive kernel in
[1/32,33/32] exact reals, C2 exchanges sign banks, C3 permutes
coordinates under simultaneous action. 2d+1 features instead of
3d+1, omits mixed quadratic terms, sharper contrast potential,
not a quality claim. Original q/k projections learn within the
declared kernel; no new parameter/state_dict layout. Explicit
spec moment_feature for adaptive_moment warm registration,
old configs default 369, active state binds feature and global
count. Original frozen assay includes both kernels, same tokens.
Cache boundaries validate all layer position/count/feature
indices. Hybrid disk retrieval keeps one digest-bound hot fine
segment per layer, discarded on catalog eviction; exact readback
before first use, measured hit/reopen and resident payload
counts. Host archival codec remains experimental, no speed
assertion. No new experiment required for ordinary P0.
Source tests written, unrun. Readiness still requires actual
native short sanity and sustained quality/cost curves.


### Pre-run readiness, not another research programme
Recovered actual head_credit restriction: original readout-only
gradient is not a full gradient of tied input/output weights.
geometric_step now uses that gradient only as a proposal when
storage aliases tok_emb; full original source must admit it,
then recompute prefix/suffix before the next signed block
proposal. Untied path unchanged in meaning; rollback on error.
Optional bounded preflight action, fresh or existing pinned
registration, cases forward/cache/memory/update on <=9 fit
tokens. Forward checks actual prefix/suffix exact equality,
cache reports native drift for AR continuation or block fork,
memory checks retained and optional hybrid fixture, update
disposable ordinary head/block proposal and objective descent.
No checkpoint published, no dev selection; finite source
fixtures unrun. Run cases separately under existing <=90s
wrapper, do not make preflight a global theorem gate.
Campaign prepare flags for stream window, moment feature and
hybrid catalog/mix/temperature, pin all in warm spec. For first
run compare existing adaptive_unified KV control against
adaptive_fibre and adaptive_moment on same warm weights/tokens;
AR and block objective curves separately. Optional signed2
feature and hybrid compare against ordinary 369 in distinct
registered spec or frozen assay. No larger programme prerequisite.
Further rank fit only after measured joint rank and actual
quality/compute; unbounded archive search, learned retrieval,
long-horizon drift and native fused kernels remain refinements.


## Dec 1 — native run launch cut
User approved moving to measurement. Source readback of PR5 774b3a7
and formal 5f20fe1: original forward/cache signatures and config
inference checked. Campaign advance --preflight now runs disposable
forward/cache/update (AR moment also memory) at initial warm step,
one bounded child per case; verifies pinned receipt identity and
does not publish a model update. Existing campaign registration
schema unchanged. Every child prints start and elapsed-completion
records, including dev shards. Existing checkpoint progress/rate/
ETA retained. All training methods now publish checkpoints and
receipts using existing fsync/no-overwrite owner; failed checkpoint
verification leaves explicit unadmitted orphan, do not delete or
overwrite it. Step allocation peaks reset individually, report
allocated-before/incremental/reserved and total measured peak.
Read-only report validates registered chain and dev identities,
emits train curves, token-weighted elapsed throughput, peaks,
ordinary AR/block and auxiliary stream/paired dev metrics.
No fabricated paths to user's warm spec or checkpoint.

### First matched native campaign (run from current clean PR5)
Use the existing receipt-bound all-active warm spec and its exact
old checkout, NOT a changed old registration. Native gfx803
environment from previous accepted runs; no CPU neural fallback.
Example shell (set actual paths first; fresh directories):

```sh
python -m scripts.x369_geometric_campaign prepare \
  --spec "$WARM_SPEC" --old-checkout "$OLD_CHECKOUT" \
  --source-head "$(git rev-parse HEAD)" --steps 96 --chunk-steps 1 \
  --hyperfabric-residual e8 --route-metric fisher_hyperfabric \
  --output "$NEW_SPEC_DIR"

python -m scripts.x369_geometric_campaign advance \
  --spec "$NEW_SPEC_DIR/spec.json" --output "$AR_RUNS" \
  --arm ar_adaptive_unified --arm ar_adaptive_fibre --arm ar_adaptive_moment \
  --prefix 32 --rounds 4 --sigma .001 --eval-rows 4 \
  --chunks 1 --every 8 --timeout 90 --preflight

python -m scripts.x369_geometric_campaign report \
  --spec "$NEW_SPEC_DIR/spec.json" --output "$AR_RUNS"
```

Use prefix 32 only if admitted rows are longer; otherwise use a
valid fixed shorter prefix for ALL arms. The initial horizon 96
covers one dedicated 8L layer sweep for 12 layers, not sustained
convergence. First invocation performs preflight, complete baseline
dev and one committed step per arm. Repeat same advance flags
with --chunks 7 then subsequent <=100 chunks; no change to
arm list, milestones or rule. Separate matched block campaign
uses same spec and a NEW output with block_adaptive_unified,
block_adaptive_fibre, block_adaptive_moment. Do not conflate AR
perplexity with masked-token exp CE. Keep first campaign ordinary
(no new paired/retrieval/stream assets unless already declared);
then a distinct warm spec with explicit valid stream window,
signed2 feature and/or moment catalog to measure recurrence
across boundaries. Use generate --decode probe for cached/full
comparison and stream_moment[_hybrid] for actual memory policy.
No GPU/kernel/CI run here. Actual local paths and native receipts
remain necessary; no more speculative architecture prerequisite.


## Dec 1 — native b301927 measured findings and corrective cut
User-supplied native report Section58: 72/77 batch PASS; process
federation 4/4 standalone (reported total 73/77); three torus
sign failures and one tied fixture failure. gfx803 pull_query
einsum nondeterminism eliminated by deterministic algorithms in
user diagnostic. KV and moment matched through step8: AR PPL
139.6212->139.9967 and 158.6746->158.9467; 16.92 vs 17.36
train tok/s, identical reported total peak; no backward. Frozen
63-target assay fibre same CE 4.223253 and 63/63 top1, 2x
logical state reduction, 26.42 vs 27.96 tok/s; signed2 4.3044
CE vs 369 4.4712, 22.38 vs 11.01 tok/s. Participation ratio
10.01..83.11, NOT exact algebraic rank. Tree no accepted coarse
sites. Cached generation KV 25.78 vs 369 5.77 tok/s. CG steps1/3
declined at 32 iters, endpoint and family steps5/7 >55% elapsed.
Phase intervention aggregate benefit not established. Reported
by user, raw external files not independently accessed here.

Fix active torus translation gather x-shift to agree with +sin
Fourier action; explicit actual tied alias in regression fixture
(no production retie or checkpoint semantic change); direct
pull/read contractions explicit batched matmul; register
deterministic algorithms true for all newly prepared matched
arms, exact source gate unchanged. Runtime receipt binds setting.
Existing b301927 runs immutable; changes require fresh spec,
not same-rule continuation. CG default128 (also signed dual),
refresh original residual on apparent convergence or every32,
restart same preconditioned system; unchanged final residual
threshold and original-source acceptance. No claimed native
convergence until user reruns. Prioritize signed2 fresh warm
spec (--moment-feature signed2), actual lower-rank projection
probe next; do not pretend low participation ratio proves rank.
User execution required; no GPU/CI/kernel run in this cut.


### Measured rank-directed refinement
Native rank_fibre assay fits joint K/V learned row-space via
greedy residual row pivots and twice reorthogonalized native
basis; no SVD/CPU solver fallback, no language weight changes.
Contract query through projected key matrix and values after
rank-coordinate attention; retain only r coordinates/token.
Explicit lossy frozen assay, reports actual joint projection
residual norm, basis Gram error, fit time, extra basis/projected
weight bytes, logical attention bytes, native time/peak, CE,
top1/logit difference on identical teacher-forced tokens.
Compare one rank per bounded invocation: --action positional
fibre_rank_assay --fibre-rank 24/48/96 --fibre-tokens 64
--fibre-block 4. Uses existing registered checkpoint at current
source, not old b301927 registration. No exact rank certificate,
no fine residual reopening in this assay, no end-to-end learned
low-rank training yet. Measure before introducing trainable
rank parameters or storage-only compression. Keep original
direct fibre as quality control. Regression source unrun.


## Dec 2 — actual consumer-relative selective rank reopening
Native user report at 41740e8: 80/80 regressions, deterministic
fibre preflight and equal full 32-row dev CE through step8; rank
24/48/96 CE penalties .698/.413/.118, speed .98/1.18/1.42x vs
full fibre, projected operator residual nonzero. Signed2 better
block expCE, still AR gap. CG remained unpaid; latest branch
c7deb588 audited, do not overwrite concurrent solver work.
The previous rank assay discards complement; previous tree uses
ambient norm and all-head admission. Neither exercises actual
coarse/fine retained source. Master CoarseFineRelativeFibreExact
e5e7a1f, ConsumerRelativeReductionKernelExact b9e946a, original
PredictiveResidual and whole-source owner rechecked.
SelectiveRankFibre retains exact original X and derived Z,
consumer key residual 24D block norms/head, value residual and
coarse value norms/head. Query uses actual numerical R R^T
metric. Score defect per site bounded by sum local Cauchy pairs;
rank selection weighted by softmax mass and score/value defect,
not raw spatial radius. One batched union of selected old sites
plus current exact site; replace actual scores, contract
signed value complement only for selected sites. Real quotient
envelope: for approximate weights a, score errors delta,
value defects epsilon, approximate output y, lower mass
L=sum a exp(-delta), error <= sum a[(exp(delta)-1)(||vhat||+||y||)
+exp(delta)epsilon]/L. Independent head bounds combine Euclidean
then output Frobenius. If estimate exceeds explicit local
output tolerance or nonfinite, original full direct fibre.
Prefill/masks exact original, no global FP bound, no global
model logit certificate. Full fine X remains on native device
in this first assay; active coordinates plus metadata and full
retained state separately charged, no net VRAM claim. Current
union may select many sites; actual reopening, fallback,
quality/cost measured. Use fibre_rank_assay --fibre-rank 96
--fibre-reopen-fraction .25 --fibre-output-tolerance .02
with existing bounded tokens/block and fresh source registration.
Compare fractions 0,.25,.5,1 and tolerance sweep, no selection
on heldout. Need exact predictive fine archive offload and
consumer-specific hierarchical budget to realize total storage
benefit; use existing KV1/fine archive codec, not new semantics.
Source-written tests unrun; no GPU/CI/kernel execution here.


### Independent-head signed DC and consumer-local reopening
Do not make one head's unresolved residual force every head to
reopen the same site. Each batch/head chooses its own indexed
fine sites, gathers original source and contracts only that
head's residual. Retain a fixed common signed residual anchor
from first chunk, score gauge cancels exactly in real softmax,
common value correction added once; all envelopes computed on
relative residual. If local projected output budget remains
unpaid, sort independent head error contributions and reopen
only enough full heads to pay the aggregate Euclidean bound,
not all layers or all heads. Nonfinite bound/failed budget
still reopens original full fibre. Receipt separates final
head-site support, candidate fine work and repeated full-head
fallback work; union site count and full retained bytes charged.
No claimed native time or storage benefit (gather workspace and
FP32 bound estimates can dominate). Exact-real common-residual
fixture written: repeated source, nonzero rank complement,
only new token per head reopened. No kernel/native test run.


## Dec 2 — P0 observed-row direct Fisher weld
Live ac0331c re-audit: actual signed dual owner still called
CG in the reduced rows, and other route steps used ambient CG.
Use a single original-system solver: A=sqrt(w)D, G=AA^T+ridge I,
x=(g-A^T G^-1 Ag)/ridge, arbitrary actual g (not assuming ideal
credit equality). On <=128 observed rows and m<d, native FP64
Cholesky solve or native SPD LDL elimination, no inverse or CPU
fallback. Cast to original dtype and recheck unchanged original
FP32 residual and positive descent; if unpaid, original bounded
CG remains explicit fallback, no tolerance relaxation. Signed
owner reuses same implementation and reports ideal contrast RHS
discrepancy. Full signed cross couplings, nullspace retained.
New duplicate/zero row and arbitrary RHS fixtures; native GPU
acceptance and timings remain unrun. Actual FP32 quantization
can still prevent convergence; do not promise 1e-15 or <1ms.
All previous registrations immutable.


### Dec 2 — adaptive signed-debt consumer cut
Recovered actual #1559 memoized consumer and certified cut,
#1560 GoldbachAdaptiveSignedDebtExact, #1561 deferred matrix
action and #1548 intrinsic components: retain original incidence
and select the smallest sufficient debt payment, not fixed
fraction or globally shared head support. BudgetedRankFibre
optional --fibre-adaptive-cut with explicit --fibre-reopen-fraction
as maximum. Fix coarse normalized masses; common lower mass
sum a exp(-delta) bounds both true and partially repaired mass.
Any partially repaired centered output is bounded by
M=max(||vhat||+epsilon). Unopened debt <=
a[(exp(delta)-1)(||vhat||+M)+exp(delta)epsilon]; descending
prefix pays minimum count for this conservative ledger, with
current site always exact. Per-head budgets combine by
Euclidean output norm bound. Group heads by actual required
count, exact head action directly if cap unpaid; no speculative
gather before known fallback. Recheck actual recomputed quotient
estimate and pay any failed head; original head bias weights
retained. Full/masked/multibatch path original. Removed
denominator clamping that could understate error on underflow.
Fine retained native source still resident; real bound evaluated
numerically, no native rounding or global logit guarantee.
Actual candidate+fallback work, zero-old-reopen, grouped
launches, planned/postcheck fallback measured. This is not a
guarantee that a useful cut exists or that grouped launch wins.
Source tests written; user runs. Compare fixed fraction,
adaptive cap and full direct on same native targets.


### Dec 2 — cold retained source, native active cut
Optional --fibre-cold-source (requires adaptive cut) retains
original exact chronological activation chunks on host; no
host neural arithmetic. Native Z, anchor and consumer radii
remain resident. Paid groups reopen only their union of source
addresses and reconstruct separate head incidence on device;
one full source transfer shared across unpaid full heads.
Immutable chunk branches, full/mask fallback preserved. This
is an uncompressed cold-storage control, not predictive packet
compression; CPU copies and synchronous transfers charged.
Assay reports actual logical device/off-device bytes, total
logical state, native GPU allocation, transfer read/write
payload/calls, fit/operator overhead and end-to-end time.
Compare resident and cold identical policy. Need measured
working-set economics before adding JQ1/KV1 packed codec and
persistent native hot chunk reuse. No CPU neural fallback,
no speed claim or exact FP certification. Source tests unrun.


### Dec 2 — reconciled whole-network P0 launch
Source re-audit: Leech initial ac0331c contains actual new
teacher/key/benchmark/student export and DSpine donor/scan
sources; keep them (see X369_EXTERNAL_TEACHER_GEOMETRY_P0_20261201.md),
not duplicate architectures. Native 41740e8 80/80 and three-arm
step8 receipts are user-reported; no native raw files accessed.
Current P0 first: fresh source-pinned matched spec with existing
warm assets, deterministic algorithms and signed2; check direct
observed-row Fisher receipts at steps1/3 (backend, FP64 and
native residual, CG fallback, actual accepted objective), then
sustain curves. Keep 41740e8 and any older source runs immutable.
No claim that a direct solve necessarily admits an FP32 update.
Use the existing 90s per-child boundary; isolate background
blaze and tmpfs quota (TMPDIR=/var/tmp as user reported), do
not silently inflate timeout or change registered settings.

P1 independent frozen assay with the current registered model:
compare full fibre, rank-only 48/96, fixed selective .25,
adaptive max .25 and .5, adaptive cold with same tolerances.
Use explicit flags --fibre-rank 96 --fibre-tokens 64
--fibre-block 4 --fibre-reopen-fraction .25
--fibre-output-tolerance .02 --fibre-adaptive-cut
and optionally --fibre-cold-source. Sweep local tolerance as
an explicit diagnostic, not global quality certification.
Record CE, prediction agreement, actual candidate + fallback
head work, zero-old cuts, bound, full retained bytes, native
state bytes, operator storage and transfer, fit and elapsed
cost. Tighter coordinate-level bounds / learned consumer basis
only justified by actual measured unpaid cuts; cold host
chunks are exact uncompressed, predictive residual archive
still optional next refinement. No claim of speed from support.
P0 external inheritance separate actual pinned teacher assets,
native teacher-fit, student erasure/export and ordinary benchmarks;
no new default dependency on teacher or drafter.
P2 signed2 hybrid long-memory quality, P3 cached block and
DSpine source draft/target verification, P4 persistent federation,
P5 kernel/ordered-real/FP interpretation. No extra theoretical
gate before actual P0 learning.

Independent local checks executed during authoring: 48 exact
rational arbitrary RHS Woodbury, 2048 synthetic adaptive-cut
bounds (max actual/bound .7118125531833324), 1024 exhaustive
minimum-count support fixtures. Reproducible script
scripts/check_x369_budgeted_fibre_sympy.py written from the
executed algorithm. The committed script and repository native
regressions have not been rerun; no native GPU or kernel/CI run.
See formal ledger #1550 feb0fed for donor audit and proof owners.


### Dec 2 — path/graph Hamiltonian as adaptive reopening policy
Actual prior BudgetedRankFibre sorted scalar debt, no graph
Hamiltonian. Recovered master Base369Ternary27PathCubeSpectralBandsExact
adead70 (path vs C3 torus), ContactHamiltonian f9d74ad (energy
is not promotion), #1562 graph transport f6aaacb (actual
incidence and reduced consumer), #1548 intrinsic signed components
d4badcb and #1550 occurrence debt owner. Use temporal open
path, NOT ring or physical hopping. Binary old-site open mask
u, current endpoint u_N=1; H(u)=sum d_i(1-u_i)+alpha_i u_i
+sum J_i(u_i-u_{i+1})^2. J scales with mean debt and inverse
squared differences of actual signed coarse coordinates and
pulled query scores. This is diagonal onsite debt plus graph
Laplacian cut action, not a quantum Hamiltonian or a physical
calibration. Explicit site/coupling prices. Min-plus two-state
DP retains exact reopened count up to cap, backtracks path
incidence; no dense matrix. Compare proposed path to existing
minimum-count cut, admit only lower graph energy AND unchanged
unpaid debt threshold; then existing actual normalized-bound
postcheck. Invalid/nonfinite/unpaid proposal retains baseline,
no gate relaxation or cancellation of unsigned bounds. Path
may spend extra fine sites within cap to reduce transitions.
Receipts graph chosen/changed counts, boundaries and charged DP
cells; actual latency, bytes and CE remain assay authority.
Native arithmetic; host receipt/index reads charged. Optional
--fibre-path-coupling 2 --fibre-path-site-cost 1 with adaptive
cut, matched sorted/resident/cold controls. Bounded path DP
O(H*N*cap), not arbitrary-graph optimality, no speed claim.
No mandatory new P0 gate. Existing direct row solve, actual
training and inference remain priority.


### Path execution: shared source materialization
Cold fine source is now memoized across all simultaneously
requested head groups (not only within a group). Retain actual
independent consumer incidences, one native source union. Current
chunk is already native: no round-trip transfer for mandatory
current endpoint or initial prefill. If any head is known unpaid,
materialize old source once and reuse it in all groups. If actual
postcheck subsequently fails, assemble original full source from
the previously opened union and only missing old addresses.
No double old-source transfer within a single consumer call.
Host indexing/copy only; immutable original source chunks.
Report actual old union, old head-site requests and current
native incidences separately. This is source-level deduplication,
not a measured PCIe improvement or bounded global archive
cache; transient native buffers still charged by GPU peak.
Tests written for zero-old path and known full head transfer.
Planner-only exact blob CPU replay (0fed552): 3/3 pytest, 1.53s,
torch 2.10.0+cpu, 90s timeout, OMP/MKL=1; 81 exhaustive
small path/cardinality comparisons (n=1..6, 3 heads each cap),
connected paid support and unpaid graph rejection. Verified
blobs 48528657b7989f2716a6e2a51e7d9f47eb3d41d2 and
2e44352b669b9c52f5c341d0981dbad4abce6afe. No full model
integration test or GPU run in that replay.


### Dec 2 — MaleCNS / connectome learning transfer audit
See [X369_MALECNS_CONNECTOME_LEARNING_TRANSFER_20261202.md](X369_MALECNS_CONNECTOME_LEARNING_TRANSFER_20261202.md).
Reuses actual dashiBRAIN PR7 signed fibre/shape/latent discovery,
PR8 sparse eligibility and matched control producers, PR9
consumer retention; formal MaleCNS joint consumer and Pareto
owners. Prioritize native local eligibility proposals on existing
signed recurrent ports with full-source acceptance, then frozen
consumer-relative circuit transfer and held-out procedure transfer.
No fly-to-language weight identity, no biological mechanism
promotion, no new theoretical gate for P0. Source audit only.


## 4 December — controlling language phase / TinyStories shared experimental receiver
See [current whole-network P0 and runnable corpus/training/CNS contracts](https://github.com/chboishabba/LeechTransformer/blob/99d914051e817f681ed43a12c8921507d0d833a3/docs/X369_P0_READY_TO_USE_20261129.md). Sustained native TinyStories and formal-language learning primary, actual pretrained operator inheritance parallel, compression supporting. Do not require physical body acceptance or TOE completion for ordinary LILA training. Existing admitted corpus + warm geometric preparation 4d271813/e5d9833a/04c61fce/17beb51d, same native tokenizer, fresh optimizer registration for new corpus. SubQ-inspired source radix decode d5780fa4, constant-work logical forest payload cc9e593a (no per-token full historical tensor enumeration); regression 446777f0. Inference only, exact source fallback counted, bounded segmented context, not proprietary SSA or unconditional linear/FP-certified claim. CNS language assay b1b2f533/97d83e70/d24cf022, same token ID mapping and original group split, independent LILA evaluator 48c609c6 and existing reverse recipient/supervisor, CE-only frozen/trainable and matched/shifted teacher keys. No physical fly prerequisite; actual source compact carrier, actual language corpus and native training still required. This is a new source integration and bounded campaign preparation, not actual TinyStories/full CNS competence, full source tests or GPU acceptance. Prior source registrations immutable. No CI.
