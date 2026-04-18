# Checkpoint Log

---

## 2026-04-18 — Phase 1 (PDE Solver)

**CHECKPOINT: Build sparse PDE operator and validate with 5 tests**
1. Previous: No code existed.
2. Rules out: Nothing yet — this is the foundation.
3. Tests: shape/interpolation, batch solve, uniform-source analytical (CV<0.3), integral conservation (λ∫φ=∫s, tol 5%), operator residual (‖Lφ+s‖/‖s‖<1e-8).
4. Success: all 5 tests pass. Failure: any residual above 1e-6 would indicate stencil error.

**Outcome:** All 5 tests PASSED. Operator residual 3×10⁻¹³. Integral conservation error 3%. Batch agreement 4×10⁻¹⁶.

---

## 2026-04-18 — Phase 2 (EnKF Oracle)

**CHECKPOINT: Replace batch forward solves with adjoint trick**
1. Previous: Initial EnKF used `solve_batch` for all N=500 members per step → ~527 ms/step → ~16 seconds per 30-step episode → infeasible for 1000-episode validation.
2. Rules out: Simple batching as a viable forward model.
3. Tests: adjoint result must match direct solve to <1e-8 relative error; validation Check 1 must still pass.
4. Success: per-step cost drops to <1 ms. Failure: sign error or bilinear weight error would break Check 1.

**Outcome:** Adjoint trick working. Per-step cost 0.51 ms (1036× speedup). Sign was initially wrong (h=+ψ·s instead of −ψ·s because Lφ=−s); corrected.

---

**CHECKPOINT: Replace full Gaussian matrix with separable decomposition**
1. Previous: Per-member Gaussian evaluation built (N,4096) exp matrix → 97 ms for N=500.
2. Rules out: Per-member exp as scalable. With T=30 and 1000 episodes, this alone would take ~49 minutes.
3. Tests: `source_response_batch` result must match direct dot-product to <1e-6.
4. Success: per-step cost for Gaussian evaluation drops to <1 ms. Failure: wrong separability assumption would corrupt h values.

**Outcome:** F = G1d @ ψ.reshape(N,N) @ G1d.T (two 64×64 matmuls). Total per-step cost ~0.5 ms.

---

**CHECKPOINT: Diagnose EnKF divergence before proposing any fix**
1. Previous: Initial validation run gave ECE=0.183 (threshold: 0.05). Hard clipping `clip(theta,0,1)` was in place.
2. Rules out: Nothing yet — diagnosis required before action.
3. Diagnostic: Run 300 episodes, find 10 worst by final Mah², plot ensemble spread vs t and Mah² vs t, report collapse timing.
4. Success: identify a specific structural cause. Failure: divergence random/unexplained.

**Outcome:** All 10 worst episodes had x*<0.05 or x*>0.95 in at least one coordinate. Collapse occurred early (t<10) and the ensemble pinned to the wrong location near the boundary. Hard clipping caused boundary pile-up — ensemble members that crossed the boundary were folded back to 0 or 1, concentrating probability mass at the boundary incorrectly.

---

**CHECKPOINT: Replace hard clipping with reflecting BCs**
1. Previous: Diagnosis showed clipping causes boundary pile-up for near-boundary sources; ECE=0.183.
2. Rules out: Clipping as a valid constraint method — it violates the Uniform prior by concentrating mass at edges.
3. Tests: Check 2 ECE must drop below 0.05 on held-out episodes; Check 3 monotonicity must hold.
4. Success: ECE<0.05 with reflecting BCs alone. Failure: ECE still high → covariance collapse is not purely a BC artifact.

**Outcome:** Reflecting BCs alone gave ECE≈0.08 — improved but not sufficient. Covariance inflation also needed.

---

**CHECKPOINT: Grid search for inflation factor r on held-out set**
1. Previous: Reflecting BCs reduced ECE from 0.183 to ~0.08 but Check 2 still failing.
2. Rules out: BC artifact as the sole cause — some ensemble collapse also present.
3. Constraint: r must be chosen on a separate held-out set (seed=99, n=400), never on the diagnostic episodes (seed=42, n=300).
4. Success: ECE<0.05 on held-out set. Failure: ECE still high, or r causes log_alpha overflow.

**Outcome:** r=2.0 chosen (ECE=0.026 on held-out set, seed=99). Inflation restricted to x* components only — applying to log_alpha caused exp overflow in subsequent Kalman update. Final validation (seed=123, n=1000, N=500, r=2.0): ECE=0.0122.

---

**CHECKPOINT: Full three-check validation with final hyperparameters**
1. Previous: r=2.0 confirmed on held-out set (seed=99). All components of oracle design locked.
2. Rules out: Any remaining calibration issues — this is the definitive pass/fail run.
3. Tests: Check 1 (1D vs analytic KF), Check 2 (ECE<0.05), Check 3 (≤3 monotonicity violations).
4. Success: all three checks pass. Failure: any failure requires further diagnosis before Phase 3.

**Outcome:** All three checks PASSED on seed=123, n=1000, N=500, r=2.0.
- Check 1: mean error 0.117σ, var rel err 0.108
- Check 2: ECE=0.0122; coverage 0.519/0.707/0.891/0.935/0.979 at α=0.5/0.7/0.9/0.95/0.99
- Check 3: 0 violations; entropy 0.47→−2.51→−3.98→−5.29 nats
