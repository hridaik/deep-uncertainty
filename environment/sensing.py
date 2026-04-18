"""Sensing episode: random-walk sensor over a static field."""
import numpy as np


class SensingEpisode:
    """
    Runs a T-step sensing trajectory over a pre-solved static field.

    The agent performs a reflected random walk; at each step it observes
    y_t = φ(p_t) + ε_t with ε_t ~ N(0, σ²).
    """

    def __init__(self, solver, T=30, step_size=0.05, obs_noise=0.01, rng=None):
        self.solver = solver
        self.T = T
        self.step_size = step_size
        self.obs_noise = obs_noise
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample_prior(self):
        """Sample θ = (x*, α*) from the prior."""
        x_star = self.rng.uniform(0.0, 1.0, size=2)
        log_alpha = self.rng.normal(0.0, 0.5)
        alpha = np.exp(log_alpha)
        return x_star, alpha

    def run(self, x_star=None, alpha=None):
        """
        Run one episode.  If θ not provided, sample from prior.

        Returns:
            positions: (T, 2)
            observations: (T,)
            x_star: (2,)
            alpha: scalar
        """
        if x_star is None or alpha is None:
            x_star, alpha = self.sample_prior()

        phi = self.solver.solve(x_star, alpha)

        # Random starting position
        p = self.rng.uniform(0.0, 1.0, size=2)

        positions = np.zeros((self.T, 2))
        observations = np.zeros(self.T)

        for t in range(self.T):
            positions[t] = p
            # Observe field at current position + noise
            obs_val = self.solver.interpolate(phi, p[None, :])[0]
            observations[t] = obs_val + self.rng.normal(0.0, self.obs_noise)
            # Reflected random walk
            direction = self.rng.normal(size=2)
            direction /= np.linalg.norm(direction) + 1e-12
            p_new = p + self.step_size * direction
            # Reflect off [0,1]² boundaries
            p_new = np.where(p_new < 0.0, -p_new, p_new)
            p_new = np.where(p_new > 1.0, 2.0 - p_new, p_new)
            p = np.clip(p_new, 0.0, 1.0)

        return positions, observations, x_star, alpha
