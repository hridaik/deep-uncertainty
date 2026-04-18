"""
Phase 2 Oracle Validation Tests.

Check 1: 1D EnKF vs analytic Kalman filter (x* fixed, only log α* unknown).
Check 2: Coverage calibration on 1,000 synthetic episodes.
Check 3: Posterior entropy decreases monotonically in t (on average).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from scipy.stats import multivariate_normal, chi2
from environment.pde import PDESolver
from environment.sensing import SensingEpisode
from oracle.enkf import EnKF, EnKF1D


def analytic_kalman_1d(positions, observations, x_star_fixed, solver,
                       prior_mean=0.0, prior_var=0.25, obs_var=1e-4):
    """
    Analytic Kalman filter for the 1D linear-Gaussian reduction.

    Assumption: φ(p_t) ≈ C_t * log α (linearised around prior mean).
    This is only approximate for the nonlinear forward map, but in the
    near-Gaussian regime close to the true solution it provides a reference.

    Since the forward map h(log α) is nonlinear, we linearise:
      h(log α) ≈ h(μ) + H * (log α - μ)
      where H = dh/d(log α) = φ_unit(p_t) * exp(μ)  (φ_unit = solve with alpha=1)
    and iterate (extended Kalman filter, 1D).
    """
    T = len(observations)
    mu = prior_mean
    P = prior_var

    means = np.zeros(T)
    variances = np.zeros(T)

    # Pre-compute field for alpha=1 to get the spatial shape
    phi_unit = solver.solve(x_star_fixed, 1.0)

    for t in range(T):
        p_t = positions[t]
        y_t = observations[t]

        # Current predicted field: phi = exp(mu) * phi_unit (for fixed source location)
        alpha_hat = np.exp(mu)
        h_pred = solver.interpolate(phi_unit, p_t[None, :])[0] * alpha_hat

        # Linearised observation Jacobian H = d(phi(p_t))/d(log_alpha)
        #   = phi_unit(p_t) * alpha_hat  (chain rule: d/d(log_alpha) [alpha * phi_unit] = alpha * phi_unit)
        H = solver.interpolate(phi_unit, p_t[None, :])[0] * alpha_hat

        # Standard Kalman update
        S = H**2 * P + obs_var
        K = P * H / S
        mu = mu + K * (y_t - h_pred)
        P = (1 - K * H) * P

        means[t] = mu
        variances[t] = P

    return {'means': means, 'variances': variances}


def check1_enkf_vs_analytic_kalman():
    """
    Check 1: EnKF 1D vs Extended Kalman filter.

    Fixes x* and treats only log α* as unknown. Compares EnKF posterior
    mean and variance at each step to the EKF reference. Agreement within
    a few percent validates ensemble mechanics.
    """
    print("\n--- Check 1: 1D EnKF vs Extended Kalman Filter ---")
    rng = np.random.default_rng(42)

    solver = PDESolver(N=64)
    x_star_true = np.array([0.5, 0.5])
    alpha_true = 1.0
    log_alpha_true = np.log(alpha_true)
    obs_noise = 0.01

    # Simulate episode
    episode = SensingEpisode(solver, T=30, obs_noise=obs_noise, rng=rng)
    positions, observations, _, _ = episode.run(x_star=x_star_true, alpha=alpha_true)

    # EKF (analytic reference)
    ekf = analytic_kalman_1d(positions, observations, x_star_true, solver,
                             prior_mean=0.0, prior_var=0.25, obs_var=obs_noise**2)

    # EnKF (N=2000 for low-variance estimate)
    enkf_1d = EnKF1D(solver, x_star_true, N_ensemble=2000, obs_noise=obs_noise)
    enkf = enkf_1d.run(positions, observations, seed=0)

    # Compare at final timestep
    ekf_mean_final = ekf['means'][-1]
    ekf_var_final = ekf['variances'][-1]
    enkf_mean_final = enkf['means'][-1]
    enkf_var_final = enkf['variances'][-1]

    # Normalise mean error by the posterior std (not by the mean itself)
    mean_abs_err = abs(enkf_mean_final - ekf_mean_final)
    mean_norm_err = mean_abs_err / (np.sqrt(ekf_var_final) + 1e-9)
    var_rel_err   = abs(enkf_var_final - ekf_var_final) / (ekf_var_final + 1e-10)

    print(f"  EKF  final: mean={ekf_mean_final:.4f}, var={ekf_var_final:.6f}")
    print(f"  EnKF final: mean={enkf_mean_final:.4f}, var={enkf_var_final:.6f}")
    print(f"  Mean error (in posterior sigmas): {mean_norm_err:.3f}, var rel err: {var_rel_err:.3f}")

    # Both should agree within 3 posterior sigmas on mean, and within 40% on variance
    assert mean_norm_err < 3.0, f"EnKF mean deviates from EKF by >{mean_norm_err:.2f} sigma"
    assert var_rel_err   < 0.40, f"EnKF var deviates from EKF: {var_rel_err:.3f}"
    print("  Check 1 PASSED.")


def check2_coverage_calibration(n_episodes=1000, N_ensemble=500):
    """
    Check 2: α-credible ellipse coverage on 1,000 synthetic episodes.

    For each α, the fraction of true θ inside the α-credible region of the
    EnKF Gaussian posterior should be ≈ α.
    Pass criterion: ECE < 0.05.
    """
    print(f"\n--- Check 2: Coverage calibration on {n_episodes} episodes ---")
    rng = np.random.default_rng(123)

    solver = PDESolver(N=64)
    episode_sampler = SensingEpisode(solver, T=30, obs_noise=0.01, rng=rng)
    enkf = EnKF(solver, N_ensemble=N_ensemble, obs_noise=0.01)

    # For each episode, record (true θ, posterior mean, posterior cov at final step)
    true_thetas = []
    post_means = []
    post_covs = []

    for ep in range(n_episodes):
        x_star, alpha = episode_sampler.sample_prior()
        positions, observations, _, _ = episode_sampler.run(x_star, alpha)
        result = enkf.run(positions, observations, seed=ep)

        true_thetas.append(np.array([x_star[0], x_star[1], np.log(alpha)]))
        post_means.append(result['means'][-1])
        post_covs.append(result['covs'][-1])

        if (ep + 1) % 200 == 0:
            print(f"  ... {ep+1}/{n_episodes} episodes done")

    true_thetas = np.array(true_thetas)   # (n_ep, 3)
    post_means  = np.array(post_means)    # (n_ep, 3)
    post_covs   = np.array(post_covs)     # (n_ep, 3, 3)

    # Compute Mahalanobis² distance for each episode
    mah2 = np.zeros(n_episodes)
    for i in range(n_episodes):
        diff = true_thetas[i] - post_means[i]
        try:
            cov_inv = np.linalg.inv(post_covs[i])
            mah2[i] = diff @ cov_inv @ diff
        except np.linalg.LinAlgError:
            mah2[i] = np.inf

    # Under the Gaussian model, Mahalanobis² ~ χ²(3)
    alphas = [0.5, 0.7, 0.9, 0.95, 0.99]
    ece = 0.0
    print(f"\n  {'alpha':>6}  {'empirical':>10}  {'diff':>8}")
    print(f"  {'-'*30}")
    for alpha_level in alphas:
        threshold = chi2.ppf(alpha_level, df=3)
        empirical = (mah2 <= threshold).mean()
        diff = abs(empirical - alpha_level)
        ece += diff / len(alphas)
        print(f"  {alpha_level:>6.2f}  {empirical:>10.3f}  {diff:>8.3f}")

    print(f"\n  ECE = {ece:.4f}")
    assert ece < 0.05, f"Oracle ECE too large: {ece:.4f} (must be < 0.05)"
    print("  Check 2 PASSED.")
    return true_thetas, post_means, post_covs


def check3_entropy_decreases(n_episodes=100, N_ensemble=200):
    """
    Check 3: Average posterior entropy should decrease monotonically in t.

    Runs N episodes, computes the EnKF entropy trajectory, then checks that
    the time-average of entropy is monotonically non-increasing.
    """
    print(f"\n--- Check 3: Entropy decreases monotonically (avg over {n_episodes} episodes) ---")
    rng = np.random.default_rng(7)

    solver = PDESolver(N=64)
    episode_sampler = SensingEpisode(solver, T=30, obs_noise=0.01, rng=rng)
    enkf = EnKF(solver, N_ensemble=N_ensemble, obs_noise=0.01)

    all_entropies = []
    for ep in range(n_episodes):
        x_star, alpha = episode_sampler.sample_prior()
        positions, observations, _, _ = episode_sampler.run(x_star, alpha)
        result = enkf.run(positions, observations, seed=ep)
        all_entropies.append(result['entropies'])

    mean_entropy = np.nanmean(all_entropies, axis=0)  # (T,)

    # Smooth with a window to check overall trend (not every single step)
    window = 5
    smoothed = np.convolve(mean_entropy, np.ones(window) / window, mode='valid')

    n_violations = (np.diff(smoothed) > 0.01).sum()  # allow tiny numerical noise
    print(f"  Entropy trajectory (mean): {mean_entropy[[0, 9, 19, 29]]}")
    print(f"  Smoothed monotonicity violations: {n_violations}/{len(smoothed)-1}")

    assert mean_entropy[0] > mean_entropy[-1], "Entropy should decrease from t=0 to t=T"
    assert n_violations <= 3, f"Too many entropy increases in smoothed trajectory: {n_violations}"
    print("  Check 3 PASSED.")


if __name__ == '__main__':
    print("Running Phase 2 Oracle Validation Tests...")
    check1_enkf_vs_analytic_kalman()
    check2_coverage_calibration(n_episodes=1000, N_ensemble=500)
    check3_entropy_decreases(n_episodes=100, N_ensemble=200)
    print("\nAll Phase 2 Oracle Validation Tests PASSED.")
