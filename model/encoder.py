"""GRU-based encoder: q_φ(z_t | y_{1:t}, p_{1:t})."""
import torch
import torch.nn as nn


class GRUEncoder(nn.Module):
    """
    Encodes a sequence of (position, observation) pairs into a Gaussian latent.

    Input at each step: concat(p_t, y_t) ∈ ℝ³
    Output: (μ_z, log σ²_z) ∈ ℝ^{dim_z} each
    """

    def __init__(self, dim_z: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.dim_z = dim_z
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(3, hidden_dim)  # (p_x, p_y, y_t) -> hidden
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.mu_head    = nn.Linear(hidden_dim, dim_z)
        self.logvar_head = nn.Linear(hidden_dim, dim_z)

    def forward(self, positions: torch.Tensor, observations: torch.Tensor):
        """
        positions:    (B, T, 2)
        observations: (B, T)

        Returns:
          mu:     (B, T, dim_z)
          logvar: (B, T, dim_z)
          h:      (B, T, hidden_dim)  — GRU hidden states
        """
        x = torch.cat([positions, observations.unsqueeze(-1)], dim=-1)  # (B, T, 3)
        x = torch.relu(self.input_proj(x))                               # (B, T, hidden)
        h, _ = self.gru(x)                                               # (B, T, hidden)
        mu     = self.mu_head(h)      # (B, T, dim_z)
        logvar = self.logvar_head(h)  # (B, T, dim_z)
        return mu, logvar, h

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterisation trick: z = μ + σ ε, ε ~ N(0,I)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps
