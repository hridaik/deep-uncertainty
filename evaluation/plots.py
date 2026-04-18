"""Reliability diagram and entropy-tracking plots."""
import numpy as np
import matplotlib.pyplot as plt
import os


def plot_reliability_diagram(coverage: dict, save_path: str = None):
    alphas = sorted(coverage.keys())
    empirical = [coverage[a] for a in alphas]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax.plot(alphas, empirical, 'o-', color='steelblue', label='Model')
    ax.set_xlabel('Nominal coverage α')
    ax.set_ylabel('Empirical coverage')
    ax.set_title('Reliability Diagram')
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def plot_entropy_tracking(model_entropies: np.ndarray, enkf_entropies: np.ndarray,
                          save_path: str = None):
    T = model_entropies.shape[1]
    ts = np.arange(T)

    m_mean = np.nanmean(model_entropies, axis=0)
    e_mean = np.nanmean(enkf_entropies, axis=0)
    m_std  = np.nanstd(model_entropies, axis=0)
    e_std  = np.nanstd(enkf_entropies, axis=0)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ts, e_mean, label='EnKF oracle', color='grey')
    ax.fill_between(ts, e_mean - e_std, e_mean + e_std, alpha=0.2, color='grey')
    ax.plot(ts, m_mean, label='Model', color='steelblue')
    ax.fill_between(ts, m_mean - m_std, m_mean + m_std, alpha=0.2, color='steelblue')
    ax.set_xlabel('Timestep t')
    ax.set_ylabel('Posterior entropy (nats)')
    ax.set_title('Entropy tracking')
    ax.legend()
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
