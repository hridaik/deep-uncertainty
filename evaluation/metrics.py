"""
Evaluation metrics — all four calibration tests.

Metric 1: Entropy tracks oracle (Spearman ρ, MAE)
Metric 2: Credible-region coverage (ECE)
Metric 3: KL to oracle at t=30
Metric 4: PIT uniformity (KS test)
"""
import numpy as np
from scipy.stats import spearmanr, ks_1samp, uniform, chi2
import torch
import math


def gaussian_entropy_3d(cov: np.ndarray) -> float:
    """Differential entropy of a 3D Gaussian: H = 0.5*(3*(1+log 2π) + log det Σ)."""
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return np.nan
    return 0.5 * (3 * (1 + math.log(2 * math.pi)) + logdet)


def metric1_entropy_tracking(model_entropies: np.ndarray, enkf_entropies: np.ndarray,
                              timesteps=(4, 9, 19, 29)):
    """
    model_entropies: (n_ep, T)
    enkf_entropies:  (n_ep, T)

    Returns per-t dict: {'rho': ..., 'mae': ..., 'pass': bool}
    """
    results = {}
    for t in timesteps:
        H_model = model_entropies[:, t]
        H_enkf  = enkf_entropies[:, t]
        mask = np.isfinite(H_model) & np.isfinite(H_enkf)
        rho, _ = spearmanr(H_model[mask], H_enkf[mask])
        mae = np.abs(H_model[mask] - H_enkf[mask]).mean()
        passed = (rho > 0.9) and (mae < 0.1)
        results[t] = {'rho': float(rho), 'mae': float(mae), 'pass': passed}
    return results


def metric2_coverage(model_means: np.ndarray, model_covs: np.ndarray,
                     true_thetas: np.ndarray, alphas=(0.5, 0.7, 0.9, 0.95, 0.99)):
    """
    model_means:  (n_ep, 3)
    model_covs:   (n_ep, 3, 3)
    true_thetas:  (n_ep, 3)

    Returns {'ece': float, 'coverage': dict, 'pass': bool}
    """
    n_ep = len(true_thetas)
    mah2 = np.zeros(n_ep)
    for i in range(n_ep):
        diff = true_thetas[i] - model_means[i]
        try:
            cov_inv = np.linalg.inv(model_covs[i])
            mah2[i] = diff @ cov_inv @ diff
        except np.linalg.LinAlgError:
            mah2[i] = np.inf

    coverage = {}
    ece = 0.0
    for alpha in alphas:
        threshold = chi2.ppf(alpha, df=3)
        emp = (mah2 <= threshold).mean()
        coverage[alpha] = float(emp)
        ece += abs(emp - alpha)
    ece /= len(alphas)

    return {'ece': float(ece), 'coverage': coverage, 'pass': ece < 0.05}


def metric3_kl_to_oracle(model_means: np.ndarray, model_covs: np.ndarray,
                          enkf_means: np.ndarray, enkf_covs: np.ndarray):
    """
    KL(q_EnKF || q_model) for Gaussians — closed form.

    Returns {'mean_kl': float, 'pass': bool}
    """
    n_ep = len(model_means)
    kls = np.zeros(n_ep)

    for i in range(n_ep):
        mu0, S0 = enkf_means[i], enkf_covs[i]   # "P" distribution (EnKF)
        mu1, S1 = model_means[i], model_covs[i]  # "Q" distribution (model)
        d = len(mu0)
        try:
            S1_inv = np.linalg.inv(S1)
            diff = mu1 - mu0
            tr_term = np.trace(S1_inv @ S0)
            quad_term = diff @ S1_inv @ diff
            _, ld0 = np.linalg.slogdet(S0)
            _, ld1 = np.linalg.slogdet(S1)
            kl = 0.5 * (tr_term + quad_term - d + ld1 - ld0)
            kls[i] = max(kl, 0.0)  # numerical safety
        except np.linalg.LinAlgError:
            kls[i] = np.nan

    mean_kl = float(np.nanmean(kls))
    return {'mean_kl': mean_kl, 'pass': mean_kl < 0.2}


def metric4_pit_uniformity(model_means: np.ndarray, model_covs: np.ndarray,
                            true_thetas: np.ndarray):
    """
    Probability Integral Transform for each scalar component.

    Returns list of {'component': int, 'ks_stat': float, 'p_value': float, 'pass': bool}
    """
    from scipy.stats import norm
    results = []
    n_ep = len(true_thetas)

    for j in range(3):
        pit_vals = np.zeros(n_ep)
        for i in range(n_ep):
            mu  = model_means[i, j]
            std = np.sqrt(max(model_covs[i, j, j], 1e-12))
            pit_vals[i] = norm.cdf(true_thetas[i, j], loc=mu, scale=std)

        stat, p = ks_1samp(pit_vals, uniform.cdf)
        results.append({
            'component': j,
            'ks_stat': float(stat),
            'p_value': float(p),
            'pass': p > 0.01,
        })

    return results


def run_all_metrics(model_means_t: np.ndarray, model_covs_t: np.ndarray,
                    model_entropies: np.ndarray,
                    enkf_means_t: np.ndarray, enkf_covs_t: np.ndarray,
                    enkf_entropies: np.ndarray,
                    true_thetas: np.ndarray,
                    timesteps=(4, 9, 19, 29)):
    """
    model_means_t:    (n_ep, T, 3)
    model_covs_t:     (n_ep, T, 3, 3)
    model_entropies:  (n_ep, T)
    enkf_means_t:     (n_ep, T, 3)
    enkf_covs_t:      (n_ep, T, 3, 3)
    enkf_entropies:   (n_ep, T)
    true_thetas:      (n_ep, 3)
    """
    final_t = -1  # last timestep

    m1 = metric1_entropy_tracking(model_entropies, enkf_entropies, timesteps)
    m2 = metric2_coverage(model_means_t[:, final_t], model_covs_t[:, final_t], true_thetas)
    m3 = metric3_kl_to_oracle(model_means_t[:, final_t], model_covs_t[:, final_t],
                               enkf_means_t[:, final_t], enkf_covs_t[:, final_t])
    m4 = metric4_pit_uniformity(model_means_t[:, final_t], model_covs_t[:, final_t], true_thetas)

    return {'metric1': m1, 'metric2': m2, 'metric3': m3, 'metric4': m4}
