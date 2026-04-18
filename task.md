# Task: Calibrated Deep Bayesian Filter for a 2D PDE-Governed Active-Sensing Problem

## Objective

Build a deep Bayesian filter that estimates a hidden source's parameters from a trajectory of noisy point measurements taken in a 2D diffusion–advection–decay field, and verify that the filter's posterior uncertainty is calibrated against an ensemble Kalman filter (EnKF) oracle. This is a calibration study: the deliverable is a set of calibration metrics, not task performance.

## Problem setup

A scalar concentration field φ(x, t) on a 2D domain evolves under a linear PDE with a hidden stationary Gaussian source. A sensor moves through the domain collecting noisy point samples. Given a trajectory of (position, measurement) pairs, estimate a posterior over the source parameters θ = (x*, α*) ∈ ℝ³.

### Field dynamics

The source is stationary, so the field of interest is the steady state. Setting ∂φ/∂t = 0 gives a linear elliptic PDE:

```
D ∇²φ − v · ∇φ − λ φ + s(x) = 0
s(x) = α* · exp(−‖x − x*‖² / (2 σ_s²))
```

With λ > 0 and Neumann BCs this operator is coercive and invertible; the solution exists and is unique.

Numerical values:

- Domain Ω = [0, 1]² on a 64 × 64 grid
- D = 0.01, v = (0.05, 0.02), λ = 0.01, σ_s = 0.05
- Neumann (zero-flux) boundary conditions

### Solving the steady state

Discretize with standard 5-point finite differences for the Laplacian and an upwind scheme (or central, if Peclet number permits) for the advection. This yields a sparse linear system `L φ = −s(θ)` of size ~4096.

**Implementation note (important for speed).** The LHS operator L depends only on fixed physical parameters, not on θ. Build it once, compute its sparse LU factorization once (use `scipy.sparse.linalg.splu`), and cache the solver. Per-episode cost is then just a back-solve: build `s(θ)` as the RHS vector, call the cached solver, done. This drops per-episode field computation to well under a millisecond, making dataset generation for ≥ 20,000 episodes trivially cheap on CPU.

Validation: on a test case with zero advection and constant source, compare against the analytic Green's-function solution; on the general case, compare against a reference from time-marching to steady state to confirm the discretization is correct.

### Sensing episode

Each episode samples θ from the prior, solves for the steady-state field once, and then runs a T = 50 step sensing trajectory over the static field:

- Agent at position p_t ∈ Ω
- Observes y_t = φ(p_t) + ε_t with ε_t ~ N(0, σ²), σ = 0.01 (bilinearly interpolate the grid field at p_t)
- Moves via a reflected random walk (step size ~0.05); no intelligent action selection is required for this task

The field does not evolve during the episode — only the sensor moves.

### Unknowns and priors

- x* ~ Uniform(Ω)
- α* ~ LogNormal(μ = 0, s = 0.5)
- Dynamics parameters (D, v, λ, σ_s) are known

## EnKF oracle

Since the field is a deterministic function of θ via the elliptic solve, the inverse problem reduces cleanly: the EnKF operates on the parameter vector (x*, log α*) only, propagating an ensemble through the forward map `θ ↦ φ(θ) ↦ φ(p_t)`.

Implement a standard stochastic ensemble Kalman filter with perturbed observations:

- Ensemble size N = 500 (oracle); also run N ∈ {100, 200, 1000} to verify convergence
- At each step t, for each ensemble member θ^(i): compute φ^(i) by back-solving the cached LU, then evaluate h^(i) = φ^(i)(p_t) via bilinear interpolation
- Update the ensemble using the Kalman gain computed from sample covariance between θ^(i) and h^(i)
- Output at each t: sample mean and covariance of (x*, log α*) across the ensemble; use this Gaussian as Q_EnKF(θ | y_{1:t})

Since one LU back-solve costs sub-millisecond, an ensemble of 500 per step is manageable — but implement the step using **batched back-solves**: `splu.solve()` accepts a dense RHS matrix of shape (N_grid, N_ensemble), so each EnKF step is one vectorized call rather than 500 Python-loop calls. This turns evaluation from hours into tens of minutes.

For iteration during development, use N = 100 ensemble members; reserve N = 500 for the final oracle results.

### Oracle validation (do this before anything else)

1. On a 1D reduction with only α* unknown and x* fixed, compare EnKF to the analytic Kalman filter; posterior means and variances should agree to within a few percent.
2. On the full 2D problem, run ≥ 1,000 synthetic episodes and verify that the EnKF's α-credible ellipses contain true θ at rates matching α (reliability diagram). The oracle must itself be calibrated, or downstream comparisons are meaningless.
3. Verify posterior concentration: average posterior entropy decreases monotonically in t.

If any of these fail, fix the oracle first. Do not proceed otherwise.

## Neural architecture

Five components trained jointly. Sizes are starting points; tune as needed.

**Encoder** `q_φ(z_t | y_{1:t}, p_{1:t})`. GRU or causal transformer over the (p, y) sequence. Input at step t: concat(p_t, y_t) ∈ ℝ³. Output: Gaussian posterior over z_t with dim_z = 32, mean and diagonal log-variance.

**LE-PDE-UQ-style transition** `p_θ((z_{t+1}, z_σ,t+1) | (z_t, z_σ,t), p_t)`. A residual MLP (3 layers) jointly evolving the state latent and an uncertainty latent z_σ of the same dimension. **Optional for this task.** Since the field is static, the transition has no physical dynamics to propagate and is redundant with the encoder. Include it only if compute budget allows — it will be needed for downstream tasks, so training it now has option value, but skipping it saves ~20% of per-iteration compute without affecting H1's result.

**Decoder** `p_ψ(y | z, p)`. Small MLP producing Gaussian mean and log-variance for the observation.

**Source-inference head** `p_η(θ | z)`. Starts as a full-covariance Gaussian over (x*, log α*) ∈ ℝ³ from the final z. If Metric 2 or 4 below fails while Metric 1 passes, upgrade to a small normalizing flow (MAF or RealNVP, ~5 blocks) — this is the most likely required upgrade.

## Training

### Data

Generate 10,000 training / 2,000 validation / 2,000 test episodes (scale up if calibration metrics are statistically underpowered, but this should be sufficient). Each episode:

1. Sample θ from prior
2. Build RHS vector s(θ); back-solve cached LU factorization to get steady-state field φ
3. Simulate 30 steps of (p_t, y_t) under a random-walk sensor, sampling from φ with bilinear interpolation and additive Gaussian noise
4. Store trajectory and θ

Cache data to disk — regenerating on the fly will dominate runtime.

### Loss

```
L = L_recon + β · L_kl + γ · L_source  [+ δ · L_consistency  if transition is included]
```

- `L_recon`: Gaussian NLL of y_t under the decoder, using reparameterized z_t ~ q_φ
- `L_kl`: KL(q_φ(z_t | history) ‖ N(0, I)), summed over t
- `L_source`: NLL of true θ under the source head, applied at multiple t ∈ {10, 20, 30} to encourage calibrated filtering, not only smoothing
- `L_consistency` (optional): MSE between the transition model's predicted (μ_z, log σ_z²) at t+1 and the encoder's posterior at t+1 given the same sequence

Start with β = 0.1, γ = 1.0, δ = 0.5. Adam, lr = 3e-4, batch size 64.

### Diagnostics during training

Log at each epoch: source-head NLL on validation, average posterior entropy (should decrease in t), reconstruction MSE, and KL term (watch for collapse toward zero, which indicates the posterior has become uninformative).

## Evaluation — the actual calibration test

On the held-out test set. All four metrics must pass.

### Metric 1 — Posterior entropy tracks the oracle

At t ∈ {5, 10, 20, 30}, for each test episode compute H_model,t = H[q_η(θ | encoded history up to t)] and H_EnKF,t from the oracle.

- Report per-t: mean absolute error |H_model − H_EnKF|, Spearman ρ across episodes
- **Pass:** Spearman ρ > 0.9 at every t, and mean absolute error < 0.1 nats

### Metric 2 — Credible-region coverage

For α ∈ {0.5, 0.7, 0.9, 0.95, 0.99}, compute the empirical fraction of test episodes for which true θ lies within the α-credible region of q_η at t = 30. Plot empirical vs nominal coverage (reliability diagram).

- **Pass:** ECE < 0.05, where ECE = Σ_α w_α · |empirical_α − α| with uniform weights

### Metric 3 — KL to oracle

At t = 30, compute KL(q_EnKF(θ | full) ‖ q_η(θ | full)) averaged over test episodes. Both distributions are Gaussian in the base setup, so this is closed form.

- **Pass:** mean KL < 0.2 nats

### Metric 4 — PIT uniformity

For each scalar component of θ, compute probability-integral-transform values across episodes and test against Uniform[0, 1] via a one-sample KS test.

- **Pass:** KS p-value > 0.01 for each component (i.e., fail to reject uniformity)

### Remediation protocol

- Metric 1 fails with entropy systematically too low → encoder collapse; raise β, check KL term isn't vanishing, consider free-bits
- Metric 1 fails with entropy too high → source head under-trained; raise γ, apply L_source at more timesteps
- Metric 2 fails while Metric 1 passes → posterior family is mis-specified; upgrade source head to a normalizing flow
- Metric 3 fails while Metrics 1–2 pass → mean is off even though spread is right; inspect source-head bias, may need auxiliary MSE on posterior mean
- Metric 4 fails for x* but not α* → spatial prior or encoder positional encoding is the issue

Document every iteration.

## Deliverables

```
repo/
  environment/      # PDE integrator, data generator, trajectory sampler
  oracle/           # EnKF + its three validation checks
  model/            # encoder, transition, decoder, source head, joint training
  evaluation/       # the four metrics + reliability-diagram plotting
  tests/            # unit tests: PDE mass conservation on closed domain,
                    # EnKF = analytic Kalman on 1D reduction, forward-pass shapes
  configs/          # hydra (or equivalent) configs for all experiments
  README.md         # reproduction instructions
  results/
    h1_report.md    # metrics, plots, iteration log, final pass/fail
    figures/
```

Use PyTorch. Do not introduce an AIF-specific library; this is a Bayesian-filter calibration study on its own terms.

## Compute environment

**Target: 8-core CPU, no GPU.** The pipeline is feasible but constrained. Expected budget:

- _Data generation:_ single-digit seconds (cached LU + back-solves).
- _EnKF oracle evaluation on test set:_ tens of minutes with batched back-solves.
- _Model training:_ ~8–16 hours for 10,000 episodes × ~30 epochs with the suggested model sizes. This is the bottleneck. Expect an overnight run.
- _Metric evaluation:_ minutes.

**CPU-specific discipline:**

- Install a PyTorch build with MKL or OpenBLAS support. Set `torch.set_num_threads(8)` explicitly; default behavior varies.
- Keep model sizes bounded: encoder hidden dim ≤ 128, latent dim ≤ 32, transition MLP width ≤ 128. Resist the urge to scale up.
- If the Gaussian source head fails Metric 2 and a flow upgrade is needed, the flow will roughly double training time; budget accordingly. Exhaust Gaussian-head tuning (β sweep, more L_source terms, free-bits) before switching to a flow.
- Batch size 64 is appropriate for CPU; going larger doesn't help throughput and hurts gradient noise.
- For development iteration, train on 2,000 episodes for 5 epochs to shake out bugs; only run the full training once the pipeline is end-to-end working.

## Scope discipline

**Out of scope:** action selection / planning / policy optimization, reward design, EFE or mutual-information objectives, comparisons against RL baselines, non-Gaussian observation noise, unknown dynamics parameters, multi-source variants. The single question being answered is: do the source head's posteriors match the EnKF oracle's? If yes on all four metrics, the task is done.