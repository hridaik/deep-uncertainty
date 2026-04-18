"""Joint filter model: encoder + decoder + source head."""
import torch
import torch.nn as nn
from model.encoder import GRUEncoder
from model.decoder import Decoder
from model.source_head import SourceHead


class DeepBayesianFilter(nn.Module):
    def __init__(self, dim_z: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.encoder     = GRUEncoder(dim_z=dim_z, hidden_dim=hidden_dim)
        self.decoder     = Decoder(dim_z=dim_z, hidden_dim=hidden_dim)
        self.source_head = SourceHead(dim_z=dim_z, hidden_dim=hidden_dim)

    def forward(self, positions: torch.Tensor, observations: torch.Tensor,
                source_timesteps=None):
        """
        positions:    (B, T, 2)
        observations: (B, T)
        source_timesteps: list of t-indices for L_source (default: [10, 20, 29])

        Returns dict with all intermediate tensors needed for the loss.
        """
        if source_timesteps is None:
            source_timesteps = [9, 19, 29]  # 0-indexed

        B, T, _ = positions.shape

        # Encode
        mu_z, logvar_z, _ = self.encoder(positions, observations)  # (B, T, dim_z)

        # Reparameterise for all t
        z = self.encoder.reparameterise(mu_z, logvar_z)  # (B, T, dim_z)

        # Decode
        y_mu, y_logvar = self.decoder(z, positions)  # (B, T)

        # Source head at selected timesteps
        source_ts_valid = [t for t in source_timesteps if t < T]
        z_src = z[:, source_ts_valid, :]  # (B, len_ts, dim_z)
        src_mu, src_L = self.source_head(z_src)  # (B, len_ts, 3), (B, len_ts, 3, 3)

        return {
            'mu_z': mu_z, 'logvar_z': logvar_z, 'z': z,
            'y_mu': y_mu, 'y_logvar': y_logvar,
            'src_mu': src_mu, 'src_L': src_L,
            'source_timesteps': source_ts_valid,
        }

    def compute_loss(self, out: dict, observations: torch.Tensor,
                     theta_true: torch.Tensor, beta: float = 0.1, gamma: float = 1.0):
        """
        observations: (B, T)
        theta_true:   (B, 3)  — (x₁*, x₂*, log α*)

        Returns dict with individual loss components and total.
        """
        B, T = observations.shape

        # L_recon: Gaussian NLL of y_t under decoder
        y_mu     = out['y_mu']       # (B, T)
        y_logvar = out['y_logvar']   # (B, T)
        l_recon  = 0.5 * ((observations - y_mu)**2 / y_logvar.exp() + y_logvar).mean()

        # L_kl: KL(q(z_t) || N(0,I)) summed over t
        mu_z    = out['mu_z']     # (B, T, dim_z)
        logvar_z = out['logvar_z']
        kl_t = -0.5 * (1 + logvar_z - mu_z.pow(2) - logvar_z.exp()).sum(dim=-1)  # (B, T)
        l_kl = kl_t.mean()

        # L_source: NLL of theta under source head at selected timesteps
        src_mu  = out['src_mu']    # (B, len_ts, 3)
        src_L   = out['src_L']     # (B, len_ts, 3, 3)
        theta_exp = theta_true.unsqueeze(1).expand_as(src_mu)  # (B, len_ts, 3)
        l_source = self.source_head.log_prob(src_mu, src_L, theta_exp).mean()

        total = l_recon + beta * l_kl + gamma * l_source
        return {
            'total': total,
            'l_recon': l_recon.item(),
            'l_kl': l_kl.item(),
            'l_source': l_source.item(),
        }

    def posterior_at_t(self, positions: torch.Tensor, observations: torch.Tensor, t: int):
        """
        Encode up to step t and return source-head posterior (mu, L, cov).
        positions:    (B, T, 2)  — use T = t+1 slice
        observations: (B, T)
        """
        pos_t = positions[:, :t + 1, :]
        obs_t = observations[:, :t + 1]
        mu_z, logvar_z, _ = self.encoder(pos_t, obs_t)
        z_t = mu_z[:, -1, :]  # use mean (no reparameterisation at eval)
        src_mu, src_L = self.source_head(z_t)
        return src_mu, src_L, self.source_head.covariance(src_L)
