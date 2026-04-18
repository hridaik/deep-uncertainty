# Deviations from task.md

---

## DEV-001 — Adjoint trick replacing batch forward solves

**Phase:** 2 (EnKF Oracle)  
**Date:** 2026-04-18

**Description:** The task.md does not specify how to compute the EnKF forward map h(θ) = φ(p_t; θ). The naive implementation uses `solve_batch` (one LU back-solve per ensemble member per step), costing ~527 ms/step for N=500. This was replaced with the adjoint trick: solve L^T ψ = w(p_t) once, then h_i = −α_i (ψ · G(x*_i)) for all members via BLAS GEMV. Per-step cost drops to ~0.5 ms.

**Scientific validity:** The adjoint trick is mathematically exact — it exploits linearity of the PDE (h = w·φ = w·(L⁻¹(−s)) = −(L^{−T}w)·s = −ψ·s). No approximation is introduced. The adjoint field ψ is the unique solution to L^T ψ = w and depends only on the sensor position p_t, not on θ. This is a standard technique in PDE-constrained optimization and data assimilation.

**Legitimacy test:** Preserves scientific validity. Metrics remain meaningful. Both methods produce identical h values (verified to <1e-8 relative error).

---

## DEV-002 — Separable Gaussian decomposition for source response

**Phase:** 2 (EnKF Oracle)  
**Date:** 2026-04-18

**Description:** The source kernel G(x; x*) = exp(−‖x−x*‖²/2σ²) is separable: G = G_x(x₁,x*₁) × G_y(x₂,x*₂). The inner product ψ·G(x*) is computed as a bilinear interpolation of the matrix F = G1d @ ψ.reshape(N,N) @ G1d.T rather than materialising the full (N,4096) Gaussian matrix per member.

**Scientific validity:** Exact for separable Gaussians. The 2D Gaussian with isotropic σ factors into a product of two 1D Gaussians over independent coordinates. F[iy,ix] = Σ_{jy,jx} G1d[iy,jy] ψ[jy,jx] G1d[ix,jx] is the exact adjoint field projected onto the source kernel basis. No approximation.

**Legitimacy test:** Preserves scientific validity. Verified against direct computation.

---

## DEV-003 — Reflecting BCs replacing hard clipping for x* ∈ [0,1]²

**Phase:** 2 (EnKF Oracle)  
**Date:** 2026-04-18

**Description:** The initial EnKF used `np.clip(theta[:,:2], 0, 1)` to enforce the spatial prior support. This was replaced with reflecting BCs: x*<0 → −x*, x*>1 → 2−x*.

**Justification:** Hard clipping caused boundary pile-up — ensemble members that crossed the boundary were folded to exactly 0 or 1, creating a point mass at the edges inconsistent with the Uniform([0,1]²) prior. Diagnosis (300 episodes, 10 worst by Mah²) confirmed all 10 worst episodes had x* near the boundary (x*<0.05 or >0.95 in at least one coordinate). Reflecting BCs are the method-of-images solution consistent with the Neumann BCs of the underlying PDE: the PDE solution in a domain with Neumann BCs is equivalent to the free-space solution with image sources at reflected positions. The reflecting BC in the ensemble thus maintains the correct physical symmetry.

**Legitimacy test:** Preserves scientific validity. Reduces ECE from 0.183 to ~0.08 before inflation tuning, and to 0.0122 after. Does not make the problem easier — sources near the boundary are genuinely harder to localise and the calibration test should reflect that.

---

## DEV-004 — Multiplicative covariance inflation on x* components only

**Phase:** 2 (EnKF Oracle)  
**Date:** 2026-04-18

**Description:** Multiplicative inflation is applied only to the spatial components (x*₁, x*₂) of the ensemble, not to log α*. The inflation factor r=2.0 was selected by grid search on a held-out set (seed=99, n=400 episodes) disjoint from both the diagnostic set (seed=42, n=300) and the final validation set (seed=123, n=1000).

**Justification:** Applying inflation to log α* caused exp overflow in the subsequent Kalman update step (alphas = exp(log_alpha) → NaN for |log_alpha| > ~700). log α* is unbounded, so multiplicative inflation around its mean is unsafe at moderate r. x* is bounded in [0,1]² by the reflecting BCs, so inflation is safe there. The physics also suggests x* collapses faster than log α* (the spatial localisation problem is harder when the sensor is far from the source), so preferential inflation of x* is appropriate.

**r=2.0 chosen on held-out set (seed=99, n=400):** ECE=0.026 at r=2.0. Grid evaluated r ∈ {1.0, 1.1, 1.2, 1.3, 1.5, 2.0, 2.5}. This set was never seen during diagnosis and is distinct from the validation set.

**Legitimacy test:** Inflation is a standard EnKF technique for finite-ensemble covariance underestimation. The restriction to spatial components is physically motivated and prevents numerical instability. The held-out selection procedure prevents data reuse contamination.
