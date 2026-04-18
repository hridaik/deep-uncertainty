"""
Diagnose EnKF divergent episodes.

Records per-step ensemble spread, mean, and true theta for N_diag episodes.
Finds the K worst Mah² episodes and plots their collapse trajectories.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2

from environment.pde import PDESolver
from environment.sensing import SensingEpisode
from oracle.enkf import EnKF


def run_diagnostic(n_episodes=300, N_ensemble=500, seed=42, save_dir='results/figures'):
    os.makedirs(save_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    solver = PDESolver(N=64)
    episode_sampler = SensingEpisode(solver, T=30, obs_noise=0.01, rng=rng)
    enkf = EnKF(solver, N_ensemble=N_ensemble, obs_noise=0.01, inflation=1.0)

    # Storage: per-episode, per-step
    T = 30
    d = 3
    all_std        = np.zeros((n_episodes, T, d))   # ensemble std per component
    all_mean       = np.zeros((n_episodes, T, d))
    all_true_theta = np.zeros((n_episodes, d))
    all_mah2_final = np.zeros(n_episodes)

    # Also record per-step Mah² to see WHEN divergence happens
    all_mah2_t = np.zeros((n_episodes, T))

    # Full ensemble trajectory for worst episodes (save raw ensemble at each step)
    # Too memory-intensive for all; we'll rerun worst episodes separately

    print(f"Running {n_episodes} diagnostic episodes (N={N_ensemble})...")

    for ep in range(n_episodes):
        x_star, alpha = episode_sampler.sample_prior()
        pos, obs, _, _ = episode_sampler.run(x_star, alpha)
        theta_true = np.array([x_star[0], x_star[1], np.log(alpha)])

        result = enkf.run(pos, obs, seed=ep)
        means = result['means']   # (T, 3)
        covs  = result['covs']    # (T, 3, 3)

        all_true_theta[ep] = theta_true
        all_mean[ep]       = means
        all_std[ep]        = np.sqrt(np.stack([np.diag(covs[t]) for t in range(T)]))

        # Per-step Mah²
        for t in range(T):
            diff = theta_true - means[t]
            try:
                ci = np.linalg.inv(covs[t])
                all_mah2_t[ep, t] = diff @ ci @ diff
            except Exception:
                all_mah2_t[ep, t] = np.nan

        all_mah2_final[ep] = all_mah2_t[ep, -1]

        if (ep + 1) % 50 == 0:
            print(f"  {ep+1}/{n_episodes}")

    print("\n--- Mah² distribution at final step ---")
    fin = all_mah2_final[np.isfinite(all_mah2_final)]
    for q in [0.50, 0.75, 0.90, 0.95, 0.99]:
        print(f"  q={q:.2f}: empirical={np.percentile(fin, q*100):.1f}  "
              f"chi2(3)={chi2.ppf(q, 3):.2f}")

    # ECE
    alphas = [0.5, 0.7, 0.9, 0.95, 0.99]
    ece = sum(abs((fin <= chi2.ppf(a, 3)).mean() - a) for a in alphas) / len(alphas)
    print(f"  ECE = {ece:.4f}")

    # Find 10 worst episodes by final Mah²
    worst_idx = np.argsort(all_mah2_final)[::-1][:10]
    print(f"\n--- 10 worst episodes (final Mah²) ---")
    for rank, ep in enumerate(worst_idx):
        print(f"  #{rank+1}: ep={ep}  Mah²={all_mah2_final[ep]:.1f}  "
              f"true_theta=[{all_true_theta[ep,0]:.3f},{all_true_theta[ep,1]:.3f},{all_true_theta[ep,2]:.3f}]  "
              f"final_mean=[{all_mean[ep,-1,0]:.3f},{all_mean[ep,-1,1]:.3f},{all_mean[ep,-1,2]:.3f}]")

    # Find when divergence starts: first step where Mah² exceeds 10× the running median
    running_median = np.nanmedian(all_mah2_t, axis=0)

    # ------- Figure 1: ensemble std vs t for worst 10 vs median episode --------
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    comp_names = ['x₁*', 'x₂*', 'log α*']
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, 10))

    # Median episode
    med_ep = np.argsort(all_mah2_final)[n_episodes // 2]

    for ci, ax in enumerate(axes):
        # Shade median episode
        ax.plot(range(T), all_std[med_ep, :, ci],
                color='steelblue', lw=2, label='Median episode', zorder=5)
        # Worst 10
        for rank, ep in enumerate(worst_idx):
            ax.plot(range(T), all_std[ep, :, ci],
                    color=colors[rank], lw=1, alpha=0.8,
                    label=f'#{rank+1} Mah²={all_mah2_final[ep]:.0f}' if rank < 3 else None)
        ax.set_title(f'Ensemble std — {comp_names[ci]}')
        ax.set_xlabel('Step t')
        ax.set_ylabel('Posterior std')
        if ci == 0:
            ax.legend(fontsize=7)
    fig.suptitle(f'EnKF: Ensemble spread for worst 10 vs median episode (N={N_ensemble})')
    fig.tight_layout()
    fig.savefig(f'{save_dir}/enkf_spread_vs_t.png', dpi=150)
    print(f"\nSaved: {save_dir}/enkf_spread_vs_t.png")

    # ------- Figure 2: Mah² vs t for worst 10 --------
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.axhline(chi2.ppf(0.95, 3), color='k', ls='--', lw=1, label='chi²₀.₉₅(3)')
    ax2.axhline(chi2.ppf(0.99, 3), color='grey', ls=':', lw=1, label='chi²₀.₉₉(3)')
    ax2.plot(range(T), running_median, color='steelblue', lw=2, label='Median across episodes')
    for rank, ep in enumerate(worst_idx):
        mah_t = all_mah2_t[ep]
        ax2.semilogy(range(T), np.clip(mah_t, 1e-3, 1e8),
                     color=colors[rank], lw=1,
                     label=f'#{rank+1} (final={all_mah2_final[ep]:.0f})' if rank < 5 else None)
    ax2.set_xlabel('Step t')
    ax2.set_ylabel('Mahalanobis² (log scale)')
    ax2.set_title(f'Mah² vs time — divergent vs median (N={N_ensemble})')
    ax2.legend(fontsize=7)
    fig2.tight_layout()
    fig2.savefig(f'{save_dir}/enkf_mah2_vs_t.png', dpi=150)
    print(f"Saved: {save_dir}/enkf_mah2_vs_t.png")

    # ------- Figure 3: collapse step analysis --------
    # For each worst episode: find the FIRST step where std(x*) < 0.02
    # (prior std ≈ 0.29, so < 0.02 is "collapsed")
    COLLAPSE_THR = 0.02  # 7% of prior std → effectively collapsed
    print(f"\n--- Collapse timing (x* std < {COLLAPSE_THR}) for worst 10 ---")
    for rank, ep in enumerate(worst_idx):
        std_x = all_std[ep, :, 0]  # x₁* component
        collapsed_steps = np.where(std_x < COLLAPSE_THR)[0]
        collapse_t = collapsed_steps[0] if len(collapsed_steps) > 0 else T
        # Was it collapsed early and wrong?
        error_at_collapse = (abs(all_mean[ep, collapse_t if collapse_t < T else -1, :2]
                                  - all_true_theta[ep, :2]).max())
        print(f"  #{rank+1} ep={ep}: x* collapse at t={collapse_t}  "
              f"x* error at collapse={error_at_collapse:.3f}  "
              f"final Mah²={all_mah2_final[ep]:.0f}")

    # Key question: does collapse happen BEFORE or AFTER divergence?
    print("\n--- Per-step Mah² for worst 3 episodes ---")
    print(f"  {'t':>3}  " + "  ".join(f"ep{worst_idx[k]:>3}" for k in range(3)))
    for t in range(T):
        vals = [f"{all_mah2_t[worst_idx[k], t]:>8.1f}" for k in range(3)]
        print(f"  {t:>3}  {'  '.join(vals)}")

    return all_std, all_mean, all_true_theta, all_mah2_t, worst_idx


if __name__ == '__main__':
    run_diagnostic(n_episodes=300, N_ensemble=500)
