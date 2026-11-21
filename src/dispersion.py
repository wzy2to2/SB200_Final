"""DESeq2-style negative binomial dispersion estimates from control cells.

1. Gene-wise MLE of log alpha_g, with per-strain log means and log size
   factors as offsets.
2. Parametric trend alpha(mu) = a0 + a1 / mu, fit as a gamma GLM with identity
   link, iteratively dropping genes whose residual ratio is outside
   (1e-4, 15).
3. MAP estimate with a normal prior on log alpha_g centred on the trend;
   genes more than 2 prior SDs above the trend keep their MLE (dispersion
   outliers), as in DESeq2.
"""

import numpy as np
import torch
from scipy.special import polygamma

from model import nb_log_prob

LOG_ALPHA_MIN = np.log(1e-6)
LOG_ALPHA_MAX = np.log(1e3)


def _fit(x, log_s, strain_onehot, log_mean, log_alpha, train_mean, prior=None,
         steps=2000, lr=0.05):
    log_mean = log_mean.clone().requires_grad_(train_mean)
    log_alpha = log_alpha.clone().requires_grad_(True)
    params = [log_alpha] + ([log_mean] if train_mean else [])
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        log_mu = log_s.unsqueeze(1) + strain_onehot @ log_mean
        loss = -nb_log_prob(x, log_mu, -log_alpha.unsqueeze(0)).sum()
        if prior is not None:
            centre, var = prior
            loss = loss + ((log_alpha - centre) ** 2).sum() / (2 * var)
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_alpha.clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX)
            log_mean.clamp_(min=-20.0)
    return log_mean.detach(), log_alpha.detach()


def _trend(mean_norm, alpha, max_iter=20):
    """Gamma-family GLM, identity link: alpha ~ a0 + a1 / mean."""
    use = (mean_norm > 0) & (alpha > 1e-4)
    coef = np.array([0.1, 1.0])
    for _ in range(max_iter):
        X = np.column_stack([np.ones(use.sum()), 1.0 / mean_norm[use]])
        y = alpha[use]
        for _ in range(50):  # IRLS for gamma / identity: weights 1 / fitted^2
            fitted = np.clip(X @ coef, 1e-8, None)
            w = 1.0 / fitted**2
            new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
            if np.allclose(new, coef, rtol=1e-8):
                break
            coef = new
        if np.any(coef <= 0):
            raise RuntimeError(f"dispersion trend has non-positive coefficients: {coef}")
        ratio = alpha / (coef[0] + coef[1] / np.where(mean_norm > 0, mean_norm, np.nan))
        new_use = (mean_norm > 0) & (alpha > 1e-4) & (ratio > 1e-4) & (ratio < 15)
        if np.array_equal(new_use, use):
            break
        use = new_use
    return coef


def estimate_dispersion(counts, log_s, strain, is_control, device="cpu"):
    """Estimate per-gene NB dispersion alpha_g from control cells.

    Returns a dict of numpy arrays: alpha (final), alpha_mle, alpha_trend,
    mean_norm (mean size-normalized control count), plus trend coefficients
    and the prior variance of log alpha.
    """
    ctrl = torch.as_tensor(is_control, dtype=torch.bool, device=counts.device)
    x = counts[ctrl].to(device, torch.float32)
    log_s = log_s[ctrl].to(device, torch.float32)
    strain = strain[ctrl].to(device)
    n_strains = int(strain.max()) + 1
    onehot = torch.nn.functional.one_hot(strain, n_strains).float()

    norm = x / log_s.exp().unsqueeze(1)
    mean_norm = norm.mean(dim=0)
    strain_mean = (onehot.T @ norm) / onehot.sum(dim=0).unsqueeze(1)
    log_mean0 = torch.log(strain_mean.clamp(min=1e-6))
    var_norm = norm.var(dim=0)
    alpha0 = ((var_norm - mean_norm) / mean_norm.clamp(min=1e-6) ** 2).clamp(1e-2, 10.0)

    log_mean, log_alpha_mle = _fit(x, log_s, onehot, log_mean0, alpha0.log(), train_mean=True)

    mean_np = mean_norm.cpu().numpy()
    alpha_mle = log_alpha_mle.exp().cpu().numpy()
    coef = _trend(mean_np, alpha_mle)
    mean_floor = mean_np[mean_np > 0].min()
    alpha_trend = coef[0] + coef[1] / np.maximum(mean_np, mean_floor)

    resid = np.log(alpha_mle) - np.log(alpha_trend)
    ok = (mean_np > 0) & (alpha_mle > 1e-4)
    mad = 1.4826 * np.median(np.abs(resid[ok] - np.median(resid[ok])))
    dof = x.shape[0] - n_strains
    prior_var = max(mad**2 - polygamma(1, dof / 2), 0.25)

    centre = torch.as_tensor(np.log(alpha_trend), dtype=torch.float32, device=device)
    _, log_alpha_map = _fit(
        x, log_s, onehot, log_mean, centre.clone(), train_mean=False,
        prior=(centre, prior_var),
    )
    alpha_map = log_alpha_map.exp().cpu().numpy()

    outlier = np.log(alpha_mle) > np.log(alpha_trend) + 2 * np.sqrt(prior_var)
    alpha = np.where(outlier, alpha_mle, alpha_map)
    alpha = np.where(mean_np > 0, alpha, alpha_trend)
    return {
        "alpha": alpha,
        "alpha_mle": alpha_mle,
        "alpha_map": alpha_map,
        "alpha_trend": alpha_trend,
        "mean_norm": mean_np,
        "trend_coef": coef,
        "prior_var": prior_var,
        "outlier": outlier,
    }
