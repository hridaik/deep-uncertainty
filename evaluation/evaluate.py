"""
Full evaluation pipeline: run EnKF oracle on test set, run model, compute all metrics.
"""
import numpy as np
import torch
import os
import json
import argparse

from environment.pde import PDESolver
from environment.data_gen import load_dataset
from oracle.enkf import EnKF
from model.filter_model import DeepBayesianFilter
from evaluation.metrics import run_all_metrics, gaussian_entropy_3d
from evaluation.plots import plot_reliability_diagram, plot_entropy_tracking


def run_enkf_on_test(test_data: dict, solver: PDESolver, N_ensemble: int = 500,
                     obs_noise: float = 0.01, save_path: str = None) -> dict:
    """Run EnKF oracle on the full test set."""
    n_ep = len(test_data['positions'])
    T = test_data['positions'].shape[1]

    if save_path and os.path.exists(save_path):
        print(f"  Loading cached EnKF results from {save_path}")
        return dict(np.load(save_path))

    enkf = EnKF(solver, N_ensemble=N_ensemble, obs_noise=obs_noise)

    enkf_means     = np.zeros((n_ep, T, 3), dtype=np.float32)
    enkf_covs      = np.zeros((n_ep, T, 3, 3), dtype=np.float32)
    enkf_entropies = np.zeros((n_ep, T), dtype=np.float32)

    for i in range(n_ep):
        pos = test_data['positions'][i]   # (T, 2)
        obs = test_data['observations'][i]  # (T,)
        result = enkf.run(pos, obs, seed=i)
        enkf_means[i]     = result['means']
        enkf_covs[i]      = result['covs']
        enkf_entropies[i] = result['entropies']

        if (i + 1) % 200 == 0:
            print(f"  EnKF: {i+1}/{n_ep} episodes")

    out = {'enkf_means': enkf_means, 'enkf_covs': enkf_covs, 'enkf_entropies': enkf_entropies}
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path, **out)
        print(f"  Saved EnKF results to {save_path}")
    return out


def run_model_on_test(model: DeepBayesianFilter, test_data: dict,
                      batch_size: int = 64, T_eval=(4, 9, 19, 29)) -> dict:
    """Run model on test set, return per-step posterior stats."""
    torch.set_num_threads(8)
    n_ep = len(test_data['positions'])
    T = test_data['positions'].shape[1]

    all_means  = np.zeros((n_ep, T, 3), dtype=np.float32)
    all_covs   = np.zeros((n_ep, T, 3, 3), dtype=np.float32)
    all_entropies = np.zeros((n_ep, T), dtype=np.float32)

    model.eval()
    pos_all = torch.from_numpy(test_data['positions'])
    obs_all = torch.from_numpy(test_data['observations'])

    with torch.no_grad():
        for i in range(0, n_ep, batch_size):
            pos = pos_all[i:i + batch_size]
            obs = obs_all[i:i + batch_size]
            B = len(pos)

            # For each evaluation timestep, encode up to t
            for t in range(T):
                pos_t = pos[:, :t + 1]
                obs_t = obs[:, :t + 1]
                mu_z, logvar_z, _ = model.encoder(pos_t, obs_t)
                z_t = mu_z[:, -1, :]  # (B, dim_z)
                src_mu, src_L = model.source_head(z_t)
                src_cov = model.source_head.covariance(src_L)
                H = model.source_head.entropy(src_L)

                all_means[i:i + B, t]  = src_mu.numpy()
                all_covs[i:i + B, t]   = src_cov.numpy()
                all_entropies[i:i + B, t] = H.numpy()

    return {'means': all_means, 'covs': all_covs, 'entropies': all_entropies}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',      default='data')
    parser.add_argument('--checkpoint',    default='checkpoints/best.pt')
    parser.add_argument('--enkf_cache',    default='results/enkf_test.npz')
    parser.add_argument('--figures_dir',   default='results/figures')
    parser.add_argument('--N_ensemble',    type=int, default=500)
    parser.add_argument('--report',        default='results/h1_report.md')
    args = parser.parse_args()

    print("Loading test data...")
    test_data = load_dataset(os.path.join(args.data_dir, 'test.h5'))
    true_thetas = np.concatenate([
        test_data['x_stars'],
        test_data['log_alphas'][:, None]
    ], axis=1)  # (n_ep, 3)

    solver = PDESolver()

    print("Running EnKF oracle on test set (may take a while)...")
    enkf_out = run_enkf_on_test(test_data, solver, N_ensemble=args.N_ensemble,
                                 save_path=args.enkf_cache)

    print("Loading model...")
    model = DeepBayesianFilter(dim_z=32, hidden_dim=128)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))

    print("Running model on test set...")
    model_out = run_model_on_test(model, test_data)

    print("Computing metrics...")
    timesteps = (4, 9, 19, 29)
    metrics = run_all_metrics(
        model_out['means'], model_out['covs'], model_out['entropies'],
        enkf_out['enkf_means'], enkf_out['enkf_covs'], enkf_out['enkf_entropies'],
        true_thetas, timesteps=timesteps,
    )

    # Plots
    print("Generating plots...")
    plot_reliability_diagram(metrics['metric2']['coverage'],
                             os.path.join(args.figures_dir, 'reliability.png'))
    plot_entropy_tracking(model_out['entropies'], enkf_out['enkf_entropies'],
                          os.path.join(args.figures_dir, 'entropy_tracking.png'))

    # Print summary
    print("\n=== EVALUATION RESULTS ===")
    print("\nMetric 1 — Entropy tracking (Spearman ρ, MAE):")
    all_pass_m1 = True
    for t, r in metrics['metric1'].items():
        status = "PASS" if r['pass'] else "FAIL"
        print(f"  t={t+1}: rho={r['rho']:.3f}, mae={r['mae']:.3f} nats  [{status}]")
        if not r['pass']: all_pass_m1 = False

    m2 = metrics['metric2']
    print(f"\nMetric 2 — Coverage ECE: {m2['ece']:.4f}  [{'PASS' if m2['pass'] else 'FAIL'}]")
    for a, emp in m2['coverage'].items():
        print(f"  alpha={a:.2f}: empirical={emp:.3f}")

    m3 = metrics['metric3']
    print(f"\nMetric 3 — KL to oracle: {m3['mean_kl']:.4f} nats  [{'PASS' if m3['pass'] else 'FAIL'}]")

    print("\nMetric 4 — PIT uniformity (KS test):")
    names = ['x₁*', 'x₂*', 'log α*']
    for r in metrics['metric4']:
        status = "PASS" if r['pass'] else "FAIL"
        print(f"  {names[r['component']]}: ks={r['ks_stat']:.3f}, p={r['p_value']:.4f}  [{status}]")

    all_pass = (all_pass_m1 and m2['pass'] and m3['pass']
                and all(r['pass'] for r in metrics['metric4']))
    print(f"\n{'ALL METRICS PASS' if all_pass else 'SOME METRICS FAIL'}")

    # Save metrics JSON
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report.replace('.md', '.json'), 'w') as f:
        json.dump(metrics, f, indent=2, default=float)
    print(f"Metrics saved to {args.report.replace('.md', '.json')}")

    return metrics


if __name__ == '__main__':
    main()
