"""
Ensemble Kalman Filter (EnKF) oracle using the adjoint trick.

State space: θ = (x₁*, x₂*, log α*) ∈ ℝ³

Adjoint trick (per step):
  1. Solve L^T ψ = w(p_t)  [one back-solve with the transpose, using bilinear weights]
  2. h_i = α_i * (ψ · G(x*_i))  [N dot products, each O(n_grid) — vectorised as BLAS GEMV]

This reduces N=500 member per-step cost from ~600 ms to ~1 ms.
"""
import numpy as np
from environment.pde import PDESolver


class EnKF:
    """Standard stochastic EnKF with perturbed observations."""

    def __init__(self, solver: PDESolver, N_ensemble: int = 500, obs_noise: float = 0.01,
                 inflation: float = 1.0):
        self.solver = solver
        self.N = N_ensemble
        self.obs_var = obs_noise**2
        self.inflation = inflation  # multiplicative covariance inflation factor

    def _forward(self, theta: np.ndarray, psi: np.ndarray) -> np.ndarray:
        """
        θ:   (N, 3) — (x₁*, x₂*, log α*)
        psi: (n_grid,) — adjoint field for current sensor position

        Returns h: (N,) predicted observations via adjoint dot products.
        """
        x_stars = theta[:, :2]
        alphas  = np.exp(theta[:, 2])
        return self.solver.source_response_batch(psi, x_stars, alphas)

    def run(self, positions: np.ndarray, observations: np.ndarray,
            seed: int | None = None) -> dict:
        """
        Run the EnKF over a full sensing trajectory.

        positions:    (T, 2)
        observations: (T,)

        Returns dict:
          means:     (T, 3)
          covs:      (T, 3, 3)
          entropies: (T,)
        """
        rng = np.random.default_rng(seed)
        T = len(observations)

        # Initialise ensemble from prior
        x_stars    = rng.uniform(0.0, 1.0, (self.N, 2))
        log_alphas = rng.normal(0.0, 0.5, (self.N, 1))
        theta = np.concatenate([x_stars, log_alphas], axis=1)  # (N, 3)

        means     = np.zeros((T, 3))
        covs      = np.zeros((T, 3, 3))
        entropies = np.zeros(T)

        for t in range(T):
            p_t = positions[t]
            y_t = observations[t]

            # Adjoint solve: one transpose back-solve
            psi = self.solver.adjoint_solve(p_t)  # (n_grid,)

            # Forward map for all members: O(N × n_grid) BLAS
            h = self._forward(theta, psi)  # (N,)

            # Ensemble statistics
            theta_mean = theta.mean(axis=0)   # (3,)
            h_mean     = h.mean()
            dtheta     = theta - theta_mean   # (N, 3)
            dh         = h - h_mean           # (N,)

            C_theta_h = (dtheta * dh[:, None]).mean(axis=0)  # (3,)
            C_hh      = (dh**2).mean() + self.obs_var

            K = C_theta_h / C_hh  # (3,)

            # Perturbed observations
            y_pert = y_t + rng.normal(0.0, np.sqrt(self.obs_var), self.N)

            theta = theta + K[None, :] * (y_pert - h)[:, None]

            # Reflecting boundary for x* ∈ [0,1]²:
            #   x* < 0  → reflect to +|x*|     (method-of-images: matches Neumann BC)
            #   x* > 1  → reflect to 2 − x*
            for _ in range(3):   # iterate in case of multiple reflections
                lo = theta[:, :2] < 0.0
                hi = theta[:, :2] > 1.0
                theta[:, :2] = np.where(lo, -theta[:, :2], theta[:, :2])
                theta[:, :2] = np.where(hi, 2.0 - theta[:, :2], theta[:, :2])
                if not (lo.any() or hi.any()):
                    break

            # Multiplicative covariance inflation (set inflation=1.0 to disable).
            # Only inflate x* — log α is unbounded so inflating it causes overflow.
            if self.inflation != 1.0:
                mu_tmp = theta.mean(axis=0)
                dth = theta - mu_tmp
                dth[:, :2] *= self.inflation   # inflate spatial components only
                theta = mu_tmp + dth
                # Re-apply reflecting after inflation
                for _ in range(3):
                    lo = theta[:, :2] < 0.0
                    hi = theta[:, :2] > 1.0
                    theta[:, :2] = np.where(lo, -theta[:, :2], theta[:, :2])
                    theta[:, :2] = np.where(hi, 2.0 - theta[:, :2], theta[:, :2])
                    if not (lo.any() or hi.any()):
                        break

            # Posterior statistics
            mu  = theta.mean(axis=0)
            dth = theta - mu
            cov = (dth.T @ dth) / (self.N - 1)

            means[t] = mu
            covs[t]  = cov
            sign, logdet = np.linalg.slogdet(cov)
            entropies[t] = (0.5 * (3 * (1 + np.log(2 * np.pi)) + logdet)
                            if sign > 0 else np.nan)

        return {'means': means, 'covs': covs, 'entropies': entropies}


class EnKF1D:
    """
    1D EnKF for the scalar reduction where only log α* is unknown and x* is fixed.
    Used for analytic Kalman filter comparison (Check 1).
    """

    def __init__(self, solver: PDESolver, x_star_fixed: np.ndarray,
                 N_ensemble: int = 500, obs_noise: float = 0.01):
        self.solver    = solver
        self.x_star    = x_star_fixed
        self.N         = N_ensemble
        self.obs_var   = obs_noise**2

    def run(self, positions: np.ndarray, observations: np.ndarray, seed=None) -> dict:
        """Returns per-step posterior mean and variance of log α*."""
        rng = np.random.default_rng(seed)
        T   = len(observations)

        log_alpha = rng.normal(0.0, 0.5, self.N)  # prior N(0, 0.25)
        means     = np.zeros(T)
        variances = np.zeros(T)

        # Precompute adjoint for each position — here we do it step by step
        x_stars_fixed = np.tile(self.x_star, (self.N, 1))  # (N, 2)

        for t in range(T):
            p_t = positions[t]
            y_t = observations[t]

            # Adjoint solve once per step
            psi = self.solver.adjoint_solve(p_t)

            # Forward: h_i = exp(log_alpha_i) * (ψ · G(x*))
            # x_star is fixed so ψ·G(x*) is the same for all members
            psi_dot_G = self.solver.source_response_batch(
                psi, x_stars_fixed[:1], np.ones(1)
            )[0]  # scalar: ψ · G(x_star)

            alphas = np.exp(log_alpha)
            h = alphas * psi_dot_G  # (N,)

            mu_la  = log_alpha.mean()
            mu_h   = h.mean()
            dla    = log_alpha - mu_la
            dh     = h - mu_h

            C_la_h = (dla * dh).mean()
            C_hh   = (dh**2).mean() + self.obs_var
            K      = C_la_h / C_hh

            y_pert    = y_t + rng.normal(0.0, np.sqrt(self.obs_var), self.N)
            log_alpha = log_alpha + K * (y_pert - h)

            means[t]     = log_alpha.mean()
            variances[t] = log_alpha.var(ddof=1)

        return {'means': means, 'variances': variances}
