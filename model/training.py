"""Training loop for the deep Bayesian filter."""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json
import time
from model.filter_model import DeepBayesianFilter
from environment.data_gen import load_dataset


class EpisodeDataset(Dataset):
    def __init__(self, data: dict):
        self.positions    = torch.from_numpy(data['positions'])     # (N, T, 2)
        self.observations = torch.from_numpy(data['observations'])  # (N, T)
        x_stars    = torch.from_numpy(data['x_stars'])              # (N, 2)
        log_alphas = torch.from_numpy(data['log_alphas'])           # (N,)
        self.thetas = torch.cat([x_stars, log_alphas.unsqueeze(-1)], dim=-1)  # (N, 3)

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        return self.positions[idx], self.observations[idx], self.thetas[idx]


def train(model: DeepBayesianFilter,
          train_data: dict, val_data: dict,
          n_epochs: int = 30,
          batch_size: int = 64,
          lr: float = 3e-4,
          beta: float = 0.1,
          gamma: float = 1.0,
          source_timesteps=None,
          checkpoint_dir: str = 'checkpoints',
          log_path: str = 'results/training_log.json',
          num_workers: int = 0):

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    torch.set_num_threads(8)
    device = torch.device('cpu')
    model = model.to(device)

    if source_timesteps is None:
        source_timesteps = [9, 19, 29]

    train_ds = EpisodeDataset(train_data)
    val_ds   = EpisodeDataset(val_data)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers)

    optimiser = torch.optim.Adam(model.parameters(), lr=lr)

    log = []
    best_val_nll = float('inf')

    for epoch in range(n_epochs):
        # --- Train ---
        model.train()
        t0 = time.time()
        train_losses = {'total': 0, 'l_recon': 0, 'l_kl': 0, 'l_source': 0}

        for pos, obs, theta in train_loader:
            pos, obs, theta = pos.to(device), obs.to(device), theta.to(device)
            optimiser.zero_grad()
            out = model(pos, obs, source_timesteps=source_timesteps)
            loss_dict = model.compute_loss(out, obs, theta, beta=beta, gamma=gamma)
            loss_dict['total'].backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            for k in train_losses:
                train_losses[k] += loss_dict[k] if isinstance(loss_dict[k], float) else loss_dict[k].item()

        n_batches = len(train_loader)
        for k in train_losses:
            train_losses[k] /= n_batches

        # --- Validate ---
        model.eval()
        val_losses = {'total': 0, 'l_recon': 0, 'l_kl': 0, 'l_source': 0}
        val_entropies = []

        with torch.no_grad():
            for pos, obs, theta in val_loader:
                pos, obs, theta = pos.to(device), obs.to(device), theta.to(device)
                out = model(pos, obs, source_timesteps=source_timesteps)
                loss_dict = model.compute_loss(out, obs, theta, beta=beta, gamma=gamma)
                for k in val_losses:
                    val_losses[k] += loss_dict[k] if isinstance(loss_dict[k], float) else loss_dict[k].item()

                # Entropy of source head at final timestep
                src_mu, src_L = model.source_head(out['z'][:, -1, :])
                H = model.source_head.entropy(src_L)
                val_entropies.append(H.mean().item())

        n_val = len(val_loader)
        for k in val_losses:
            val_losses[k] /= n_val
        mean_entropy = float(np.mean(val_entropies))

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch+1:3d}/{n_epochs} | "
            f"train_nll={train_losses['l_source']:.4f} "
            f"val_nll={val_losses['l_source']:.4f} "
            f"recon={val_losses['l_recon']:.4f} "
            f"kl={val_losses['l_kl']:.4f} "
            f"H={mean_entropy:.3f} "
            f"({elapsed:.0f}s)"
        )

        entry = {'epoch': epoch + 1, 'train': train_losses, 'val': val_losses,
                 'entropy': mean_entropy}
        log.append(entry)

        if val_losses['l_source'] < best_val_nll:
            best_val_nll = val_losses['l_source']
            torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'best.pt'))

    torch.save(model.state_dict(), os.path.join(checkpoint_dir, 'final.pt'))
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)

    return log


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'data'
    print("Loading data...")
    train_data = load_dataset(os.path.join(data_dir, 'train.h5'))
    val_data   = load_dataset(os.path.join(data_dir, 'val.h5'))

    model = DeepBayesianFilter(dim_z=32, hidden_dim=128)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    train(model, train_data, val_data, n_epochs=30, batch_size=64,
          checkpoint_dir='checkpoints', log_path='results/training_log.json')
