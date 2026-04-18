"""Source-inference head: p_η(θ | z) — full-covariance Gaussian over (x*, log α*)."""
import torch
import torch.nn as nn
import math


class SourceHead(nn.Module):
    """
    Maps z_t -> full-covariance Gaussian over θ = (x₁*, x₂*, log α*) ∈ ℝ³.

    Parameterises the covariance via a lower-triangular Cholesky factor L,
    so Σ = L L^T is positive-definite by construction.
    """

    DIM_THETA = 3

    def __init__(self, dim_z: int = 32, hidden_dim: int = 128):
        super().__init__()
        d = self.DIM_THETA
        self.net = nn.Sequential(
            nn.Linear(dim_z, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head    = nn.Linear(hidden_dim, d)
        # Lower-triangular entries: d*(d+1)/2 = 6 values
        self.chol_head  = nn.Linear(hidden_dim, d * (d + 1) // 2)

    def _chol_from_flat(self, flat: torch.Tensor) -> torch.Tensor:
        """
        flat: (..., 6) -> L (..., 3, 3) lower triangular with positive diagonal.
        """
        d = self.DIM_THETA
        L = torch.zeros(*flat.shape[:-1], d, d, device=flat.device, dtype=flat.dtype)
        idx = 0
        for i in range(d):
            for j in range(i + 1):
                if i == j:
                    L[..., i, j] = torch.exp(flat[..., idx])  # positive diagonal
                else:
                    L[..., i, j] = flat[..., idx]
                idx += 1
        return L

    def forward(self, z: torch.Tensor):
        """
        z: (B, dim_z) or (B, T, dim_z)

        Returns:
          mu:   (..., 3)
          L:    (..., 3, 3)  Cholesky factor of covariance
        """
        h = self.net(z)
        mu   = self.mu_head(h)
        flat = self.chol_head(h)
        L    = self._chol_from_flat(flat)
        return mu, L

    def log_prob(self, mu: torch.Tensor, L: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """
        Gaussian NLL in log form: -log p(θ | z).

        mu:    (..., 3)
        L:     (..., 3, 3)
        theta: (..., 3)

        Returns: (...,) negative log-likelihood (summed over theta dims).
        """
        d = self.DIM_THETA
        diff = theta - mu  # (..., 3)

        # Solve L x = diff  (forward substitution)
        x = torch.linalg.solve_triangular(L, diff.unsqueeze(-1), upper=False).squeeze(-1)

        mah2 = (x**2).sum(dim=-1)  # Mahalanobis² = diff^T Σ^{-1} diff

        # log det Σ = 2 * sum log diag(L)
        log_det = 2.0 * torch.diagonal(L, dim1=-2, dim2=-1).log().sum(dim=-1)

        nll = 0.5 * (mah2 + log_det + d * math.log(2 * math.pi))
        return nll

    def entropy(self, L: torch.Tensor) -> torch.Tensor:
        """
        Differential entropy of N(μ, LL^T):
        H = 0.5 * (d*(1 + log(2π)) + log det Σ)
          = 0.5 * (d*(1 + log(2π)) + 2 sum log diag(L))
        """
        d = self.DIM_THETA
        log_det = 2.0 * torch.diagonal(L, dim1=-2, dim2=-1).log().sum(dim=-1)
        return 0.5 * (d * (1.0 + math.log(2 * math.pi)) + log_det)

    def sample(self, mu: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        """Sample θ ~ N(mu, L L^T)."""
        eps = torch.randn_like(mu)
        return mu + (L @ eps.unsqueeze(-1)).squeeze(-1)

    def covariance(self, L: torch.Tensor) -> torch.Tensor:
        """Recover full covariance Σ = L L^T."""
        return L @ L.transpose(-1, -2)
