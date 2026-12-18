# X369 Geometric Consumer-Sufficiency, Signed Residual & Steering Max-Cut (2026-12-18)

Replaces ad-hoc random population search with the formal P0.1–P0.9 max-cut derived from `dashi_agda` (`Base369Ternary27HypervoxelFabricGeometryExact`, `SelfIndexingHyperfabricTetrationExact`, `Leech369TrialecticWaveLearningArchitectureBidiExact`, `X369ConsumerSufficientCompressionNoGoExact`, `X369RecursiveHypervoxelPantsSameObjectExact`) and `dashiCORE` (`x369_task.rs`, `x369_task_geometry.rs`, `x369_conditional_learning.rs`, `x369_junction_learning.rs`).

## Controlling P0 Max-Cut

| Priority | Deliverable | Mathematical / Implementation Contract |
| --- | --- | --- |
| **P0.1** | **Fix acquisition-to-`PackedTask` correspondence** | Eliminate router/history/bias/codebook divergence between `x369_ternary_structured_acquire.comp` and `PackedTask` (`X369GEO1`). One `TaskModel` governs acquisition, verification, evaluation, and generation. |
| **P0.2** | **Recover `45.46%` (`7,332 / 16,128`) incumbent comparator** | Stage the architecture-federation / context-residual predictor `B(x)` as a frozen baseline and residual teacher on `development.tokens`. |
| **P0.3** | **Consumer-sufficiency ceiling & collision diagnostics** | Measure $A_{\max}(q) = \frac{1}{N} \sum_z \max_y N(z, y)$ and state-support cardinality on training and held-out representations to separate readout underutilisation from recurrent state collapse. |
| **P0.4** | **Reverse-solve exact geometric readout** | Solve $\Phi C = Y \pmod 3$ over $\mathbb{F}_3$ from $(h_t, y_t)$ via affine restriction and conditional coefficient acquisition, retaining compatible alternatives under whole-token loss $L_{\mathrm{token}} = 1 - \prod_d (1 - (\hat y_d - y_d)^2)$. |
| **P0.5** | **Signed residual learning against incumbent** | Learn $R_\theta(h)$ targeting $r = y - B(x) \pmod 3$, gated by causal features and scored by net gain $\Delta A = (G - L)/N$. |
| **P0.6** | **Native 27-term trialectic basis acquisition** | Incremental demand-driven acquisition over the complete $\mathbb{F}_3^3$ basis $\{a^i b^j c^k : i,j,k \in \{0,1,2\}\}$ (1 constant + 6 unary + 12 pairwise + 8 triadic) justified by contradiction witnesses. |
| **P0.7–P0.8** | **Demand-driven fibre splitting & reversible steering** | Split colliding fibres $q'(h) = (q(h), r(h))$ maximizing $\Delta(r)$, plus affine/geometric steering $W\delta = y^+ - y^-$ preserving $W_{\mathrm{keep}}\delta = 0$ evaluated against random, shuffled, unsteered, and held-out controls. |
| **P0.9** | **GPU shared forward + atomic publication & verification** | Single atomic checkpoint bundle, full-corpus SHA-256 identity, RX 580 parity (`task_parity`, `geo_trace`), and matched evaluation vs `45.46%`. |
