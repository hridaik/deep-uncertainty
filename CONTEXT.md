# Context — Non-Obvious Reasoning

This file records the physics, math, and statistical arguments behind non-obvious decisions. Not results, not code — the insight.

---

## Why the adjoint trick works and why the sign is negative

The PDE operator satisfies Lφ = −s, where L is the discretised diffusion-advection-decay operator (it is negative-definite by construction). The observation model is h(θ) = φ(p_t; θ), the field value at the sensor position. Bilinear interpolation writes this as h = w · φ, where w is a sparse weight vector with 4 nonzero entries.

Substituting: h = w · (L⁻¹(−s)) = −w^T L⁻¹ s.

By the adjoint identity (L⁻¹)^T = (L^T)⁻¹:
h = −((L^T)⁻¹ w) · s = −ψ · s

where ψ solves L^T ψ = w.

The key insight is that ψ depends only on the sensor position p_t, not on the source parameters θ. So for a given step t, one transpose back-solve gives ψ, and then h_i = −α_i (ψ · G(x*_i)) for all N ensemble members simultaneously via dot products. This is exact, not an approximation.

The sign is negative: implementing h = +ψ · s would be wrong and would invert the effective Kalman gain direction.

---

## Why the 2D Gaussian source is separable

The source kernel is G(x; x*) = exp(−((x₁−x*₁)² + (x₂−x*₂)²) / 2σ²).

This factors as exp(−(x₁−x*₁)²/2σ²) × exp(−(x₂−x*₂)²/2σ²) = G1d(x₁, x*₁) × G1d(x₂, x*₂).

So the dot product ψ · G(x*) = Σ_{i,j} ψ[i,j] G1d[i, i*] G1d[j, j*], which is a matrix bilinear form: (G1d @ ψ.reshape(N,N) @ G1d.T)[i*, j*].

Precomputing F = G1d @ ψ.reshape(N,N) @ G1d.T (two N×N matmuls, ~0.5 ms for N=64) and then bilinearly interpolating F at each x*_i gives h without materialising any per-member matrix. This works because the Gaussian is the product of two independent 1D Gaussians — it would not work for a non-separable kernel.

---

## Why hard clipping corrupts the posterior near the boundary

When an ensemble member's x* crosses the boundary during the Kalman update, clipping it to [0,1] concentrates probability mass at exactly 0 or 1. This creates a spike in the empirical distribution that has no counterpart in the true posterior — the prior is Uniform([0,1]²), which has no boundary mass. The effect is worst when the true source is near the boundary, because many members are updated toward the boundary and then clipped there.

The consequence for Mahalanobis² calibration: the covariance computed from the clipped ensemble underestimates uncertainty (the spread appears small because all boundary members are at the same point), but the mean is not pulled to the correct location. So the ensemble is confidently wrong — exactly the failure mode that produces high Mah² and inflated ECE.

---

## Why reflecting BCs are physically correct (method of images)

The underlying PDE has Neumann boundary conditions (∂φ/∂n = 0). The Neumann Green's function on [0,1]² is equivalent to the free-space Green's function summed over all image sources obtained by reflecting across each boundary face. This is the method of images.

When an ensemble member's x* is updated to a value outside [0,1]², the reflecting BC x* → −x* (for x*<0) or 2−x* (for x*>1) is exactly the image location of a source that crossed the boundary. So the reflected ensemble member represents a physically valid image source in the Neumann-extended domain. The prior distribution under reflection is still Uniform([0,1]²) (the reflection maps [0,1]² to itself bijectively), so no probability mass accumulates at the boundary.

In practice, 3 reflection iterations handle the case of large updates (e.g., a step that crosses both walls). More than 3 is almost never needed for N=500 and realistic Kalman gains.

---

## Why inflation is restricted to x* and not log α*

**The numerical hazard.** Multiplicative inflation scales deviations from the mean: d_i → r × d_i. For bounded x* ∈ [0,1]², reflecting BCs re-contain any inflated members. For log α* ∈ ℝ there is no bound. After inflation, the Kalman update exponentiates: α_i = exp(log α*_i). If |log α*_i| exceeds ~700 for any member (which happens at r=2.0 once log α* deviations grow), exp overflows to NaN and the entire ensemble collapses. This was observed empirically: inflation of log α* at r≥1.5 produced NaN ensembles.

**Why log α* does not need inflation.** Ensemble collapse happens when the Kalman update overcorrects, compressing the ensemble more than the true posterior would. The rate of collapse depends on how sensitively the observation h varies with each parameter component.

For x*: h = −α (ψ · G(x*)), where G is a narrow Gaussian (σ=0.05). The gradient ∂h/∂x* is proportional to the gradient of G, which is large near x* — a small displacement of the source significantly changes the observation. This makes the Kalman gain for x* large and the update aggressive, causing rapid covariance contraction.

For log α*: h is linear in α = exp(log α*), so ∂h/∂(log α*) = h. The gain for log α* is proportional to the observation itself, not to a derivative of G. Every observation contributes roughly equally to log α* estimation, and the updates are well-scaled. Log α* does not collapse in the first few steps — it collapses later, after x* has been determined and the scale ambiguity resolves.

Empirical confirmation: the spread diagnostics showed x* std fell below 0.02 (from prior ~0.29) within the first 10 steps in the worst episodes, while log α* std typically remained above 0.1 throughout. The collapse problem is spatial, not scalar.

---

## Why r=2.0 and not the spec's anticipated 1.05–1.5

Standard EnKF inflation at r=1.05–1.5 is calibrated for linear Gaussian ensembles where the only source of covariance underestimation is finite-N sampling noise. With N=500, that sampling bias is ≈1/N ≈ 0.2%, so r~1.01 should suffice for that source alone. The 1.5 upper end of the conventional range targets small ensembles (N≈50) or strong localisation. Our setup violates three of the assumptions behind that range, each pushing r upward.

**1. Nonlinear observation model for x*.** h = −α (ψ · G(x*)) is nonlinear in x* through the Gaussian kernel G. The EnKF Kalman gain is computed from the sample cross-covariance Cov(x*, h), which linearises around the current ensemble mean. For a nonlinear h, this linearisation underestimates the true posterior variance — the filter is overconfident about x* after each update. This is the standard "EnKF nonlinear bias" and requires more inflation to correct than the linear case.

**2. Reflecting BCs reduce apparent spread near boundaries.** After reflection, members that crossed the boundary are folded back. A member at position −ε maps to +ε, which is close to the mean rather than far from it. This reduces the empirical standard deviation of the ensemble relative to the true spread of the posterior. The sample covariance underestimates uncertainty. Near the boundary (which is where divergence was worst), this effect is largest. Inflation must counteract both the EnKF linearisation bias and the folding-induced spread reduction.

**3. Partial inflation amplifies the required factor.** We inflate only x* (2 of 3 dimensions). If all three components needed inflation by a factor r_full to achieve calibration, restricting inflation to x* means those two dimensions must carry the full correction burden. The spatial coverage ECE drives the aggregate ECE, so the x* inflation factor needs to be larger than r_full to achieve the same aggregate coverage.

**Combined effect.** Each of the three mechanisms adds to the required r independently. Their combination — nonlinear h, reflecting-BC spread reduction, partial inflation — pushed the empirical optimum to r=2.0, well above the 1.05–1.5 range. This is not a pathological result; it is what the held-out grid search found, and the final ECE=0.012 on the validation set confirms r=2.0 is appropriate for this specific configuration.

**What this means for downstream phases.** If the PDE parameters, sensor noise, or ensemble size change, r should be re-tuned — it is not a universal constant. The 1.05–1.5 range in the spec was a prior expectation based on standard linear EnKF; the actual value required for this nonlinear, boundary-constrained, partially-inflated problem is larger.

---

## Why the inflation factor must come from a separate held-out set

The diagnostic set (seed=42, n=300) was used to identify the failure mode (boundary pile-up). If we then tuned r on the same episodes, we would be selecting r to correct precisely the errors that happened to appear in those 300 draws — which may not represent the full distribution. The validation set (seed=123, n=1000) is the definitive check. Using it for tuning would invalidate it as a check.

The solution is a third set (seed=99, n=400) used only for r selection. Once r=2.0 is chosen from this set, it is frozen and the validation set is used exactly once to report final numbers. This three-way split (diagnostic / hyperparameter / validation) is the minimum structure that prevents data reuse contamination in a calibration study.

---

## Why ECE via chi²(3) Mah² is the right coverage check

The posterior over θ = (x*₁, x*₂, log α*) is 3-dimensional. If the EnKF posterior is a well-calibrated Gaussian, then the Mahalanobis distance squared (θ_true − μ)^T Σ⁻¹ (θ_true − μ) follows a chi²(3) distribution. Coverage at nominal level α corresponds to the fraction of episodes where Mah² < chi²_α(3). The ECE is the mean absolute deviation between empirical and nominal coverage across a set of α values.

This is a strict calibration test because it checks the full covariance structure, not just marginal variances. A filter that gets the marginal variances right but ignores correlations will fail this test. For a 3-parameter problem with correlated parameters (x* and log α* are correlated through the observation model), this matters.
