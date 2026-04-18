"""
Dataset generation and HDF5 caching.

Generates train/val/test episodes and writes to disk.
"""
import numpy as np
import h5py
import os
import time
from environment.pde import PDESolver
from environment.sensing import SensingEpisode


def generate_dataset(n_episodes: int, T: int = 30, obs_noise: float = 0.01,
                     seed: int = 0, solver: PDESolver = None) -> dict:
    """
    Generate a dataset of sensing episodes.

    Returns dict with keys:
      positions:     (n_episodes, T, 2)
      observations:  (n_episodes, T)
      x_stars:       (n_episodes, 2)
      log_alphas:    (n_episodes,)
    """
    if solver is None:
        solver = PDESolver()

    rng = np.random.default_rng(seed)
    episode = SensingEpisode(solver, T=T, obs_noise=obs_noise, rng=rng)

    positions    = np.zeros((n_episodes, T, 2), dtype=np.float32)
    observations = np.zeros((n_episodes, T),    dtype=np.float32)
    x_stars      = np.zeros((n_episodes, 2),    dtype=np.float32)
    log_alphas   = np.zeros(n_episodes,         dtype=np.float32)

    t0 = time.time()
    for i in range(n_episodes):
        pos, obs, xs, alpha = episode.run()
        positions[i]    = pos
        observations[i] = obs
        x_stars[i]      = xs
        log_alphas[i]   = np.log(alpha)

        if (i + 1) % 1000 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            print(f"  {i+1}/{n_episodes} episodes ({rate:.0f} eps/s)")

    return {
        'positions': positions,
        'observations': observations,
        'x_stars': x_stars,
        'log_alphas': log_alphas,
    }


def save_dataset(data: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, 'w') as f:
        for k, v in data.items():
            f.create_dataset(k, data=v, compression='gzip', compression_opts=4)
    print(f"  Saved {path}")


def load_dataset(path: str) -> dict:
    with h5py.File(path, 'r') as f:
        return {k: f[k][:] for k in f.keys()}


def generate_and_cache_all(data_dir: str = 'data',
                           n_train: int = 10_000,
                           n_val: int = 2_000,
                           n_test: int = 2_000,
                           T: int = 30,
                           force: bool = False):
    """Generate all splits unless cached files exist."""
    solver = PDESolver()
    splits = [
        ('train', n_train, 0),
        ('val',   n_val,   1),
        ('test',  n_test,  2),
    ]
    for split, n, seed in splits:
        path = os.path.join(data_dir, f'{split}.h5')
        if os.path.exists(path) and not force:
            print(f"  {split}: already cached at {path}")
            continue
        print(f"  Generating {split} ({n} episodes)...")
        data = generate_dataset(n, T=T, seed=seed * 100_000, solver=solver)
        save_dataset(data, path)


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'data'
    generate_and_cache_all(data_dir)
