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

Multiplicative inflation works by scaling ensemble deviations from the mean: d_i → r × d_i. For a bounded variable like x* ∈ [0,1]², this is safe — the reflecting BCs re-contain any members that are inflated outside the domain.

For log α* ∈ ℝ, there is no bound. After inflation, the Kalman update computes α_i = exp(log α*_i). If |log α*_i| exceeds ~700 (roughly r × max deviation), exp overflows to NaN, and the entire ensemble collapses. The physical motivation for log-parameterising α* is exactly that it is log-normally distributed — inflation of log α* does not correspond to a natural operation on the original scale.

The spatial dimensions are the ones that tend to collapse first (the sensor trajectory provides strong evidence about x* once it gets close, leading to rapid covariance contraction). Inflation of x* only targets the component where ensemble collapse is causing the coverage failure, without touching log α* where the ensemble remains well-spread.

---

## Why the inflation factor must come from a separate held-out set

The diagnostic set (seed=42, n=300) was used to identify the failure mode (boundary pile-up). If we then tuned r on the same episodes, we would be selecting r to correct precisely the errors that happened to appear in those 300 draws — which may not represent the full distribution. The validation set (seed=123, n=1000) is the definitive check. Using it for tuning would invalidate it as a check.

The solution is a third set (seed=99, n=400) used only for r selection. Once r=2.0 is chosen from this set, it is frozen and the validation set is used exactly once to report final numbers. This three-way split (diagnostic / hyperparameter / validation) is the minimum structure that prevents data reuse contamination in a calibration study.

---

## Why ECE via chi²(3) Mah² is the right coverage check

The posterior over θ = (x*₁, x*₂, log α*) is 3-dimensional. If the EnKF posterior is a well-calibrated Gaussian, then the Mahalanobis distance squared (θ_true − μ)^T Σ⁻¹ (θ_true − μ) follows a chi²(3) distribution. Coverage at nominal level α corresponds to the fraction of episodes where Mah² < chi²_α(3). The ECE is the mean absolute deviation between empirical and nominal coverage across a set of α values.

This is a strict calibration test because it checks the full covariance structure, not just marginal variances. A filter that gets the marginal variances right but ignores correlations will fail this test. For a 3-parameter problem with correlated parameters (x* and log α* are correlated through the observation model), this matters.
