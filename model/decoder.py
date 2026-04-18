"""Decoder: p_ψ(y | z, p) — Gaussian observation model."""
import torch
import torch.nn as nn


class Decoder(nn.Module):
    """
    Maps (z_t, p_t) -> Gaussian(y_t).
    Returns mean and log-variance of the predicted observation.
    """

    def __init__(self, dim_z: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_z + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head     = nn.Linear(hidden_dim, 1)
        self.logvar_head = nn.Linear(hidden_dim, 1)

    def forward(self, z: torch.Tensor, positions: torch.Tensor):
        """
        z:         (B, T, dim_z)
        positions: (B, T, 2)

        Returns:
          mu:     (B, T)
          logvar: (B, T)
        """
        x = torch.cat([z, positions], dim=-1)  # (B, T, dim_z+2)
        h = self.net(x)
        mu     = self.mu_head(h).squeeze(-1)      # (B, T)
        logvar = self.logvar_head(h).squeeze(-1)  # (B, T)
        return mu, logvar
