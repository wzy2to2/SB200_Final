"""Empirical Bayes shrinkage of TF-only effects (adaptive shrinkage, as in Stephens 2017, `ashr`).

For each TF j, the effects delta_jg = a_j G_jg across genes get a prior

    delta_jg ~ pi_j0 * point mass at 0  +  sum_k pi_jk * N(0, s_k^2)

on a fixed grid of scales s_k. With the Wald approximation delta_hat ~ N(delta, se^2),
the marginal of delta_hat under component k is N(0, s_k^2 + se^2), so the weights
pi_j are fitted per TF by EM. A Dirichlet weight on the null component (as in ashr)
makes the fit prefer zero effects unless the data say otherwise.

Each component's posterior is normal, so the posterior mean (the shrunk effect),
posterior SD and local false discovery rate (lfdr, the posterior probability that
delta = 0) are closed form. A TF whose knockdown changes nothing gets pi_j0 near 1
and its effects shrink to about 0; large, well-measured effects are left nearly as
they are.

Run from the repo root:
    python src/shrinkage.py results/grn_tf_only.pt
reads results/grn_tf_only_wald.pt and writes results/grn_tf_only_eb.pt with the
posterior mean, posterior SD and lfdr (genes x TFs, float32) and the fitted weights.
"""

import argparse
from pathlib import Path

import numpy as np
import torch


def default_grid(n=24, smallest=0.005, mult=np.sqrt(2.0)):
    """Prior scales: 0 (the null) and a geometric sequence; the default reaches ~20 on the log scale."""
    return np.concatenate([[0.0], smallest * mult ** np.arange(n)])


def _log_normal(x, var):
    return -0.5 * (np.log(2 * np.pi * var) + x ** 2 / var)


def adaptive_shrinkage(effect, se, grid=None, null_weight=10.0, iters=5000, tol=1e-7):
    """EB shrinkage per column (TF) of `effect` (genes x TFs) given its standard errors.

    Entries with non-finite or non-positive se are not used to fit the prior and
    are returned with posterior mean 0, posterior SD inf and lfdr 1.
    Returns dict with post_mean, post_sd, lfdr (genes x TFs), pi (TFs x K) and grid.
    """
    grid = default_grid() if grid is None else np.asarray(grid, dtype=float)
    assert grid[0] == 0, "the first grid scale must be 0 (the null component)"
    effect = np.asarray(effect, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    ok = np.isfinite(se) & (se > 0) & np.isfinite(effect)
    x = np.where(ok, effect, 0.0)
    s2 = np.where(ok, se, 1.0) ** 2
    G, R = x.shape
    K = len(grid)
    out = {k: np.empty((G, R)) for k in ("post_mean", "post_sd", "lfdr")}
    pi_all = np.empty((R, K))
    alpha = np.ones(K)
    alpha[0] = null_weight                              # Dirichlet weights; >1 on the null favours zero effects
    for j in range(R):
        m = ok[:, j]
        if not m.any():
            out["post_mean"][:, j], out["post_sd"][:, j], out["lfdr"][:, j] = 0.0, np.inf, 1.0
            pi_all[j] = np.eye(K)[0]
            continue
        xj, vj = x[m, j][:, None], s2[m, j][:, None]
        tot = vj + grid[None, :] ** 2                   # marginal variance per gene and component
        loglik = _log_normal(xj, tot)                   # (genes, K)
        lmax = loglik.max(axis=1, keepdims=True)
        lik = np.exp(loglik - lmax)
        # Start mostly null: tiny scales are nearly indistinguishable from 0, so EM moves mass between
        # them slowly and a uniform start leaves part of the null spread over them.
        pi = np.full(K, 0.1 / (K - 1))
        pi[0] = 0.9
        for _ in range(iters):
            weighted = lik * pi
            resp = weighted / weighted.sum(axis=1, keepdims=True)
            new = np.maximum(resp.sum(axis=0) + alpha - 1, 0)
            new /= new.sum()
            done = np.abs(new - pi).max() < tol
            pi = new
            if done:
                break
        weighted = lik * pi
        resp = weighted / weighted.sum(axis=1, keepdims=True)
        shrink = grid[None, :] ** 2 / tot               # posterior mean factor per component (0 for the null)
        mean_k = shrink * xj
        var_k = shrink * vj
        pm = (resp * mean_k).sum(axis=1)
        second = (resp * (var_k + mean_k ** 2)).sum(axis=1)
        out["post_mean"][:, j] = 0.0
        out["post_sd"][:, j] = np.inf
        out["lfdr"][:, j] = 1.0
        out["post_mean"][m, j] = pm
        out["post_sd"][m, j] = np.sqrt(np.maximum(second - pm ** 2, 0))
        out["lfdr"][m, j] = resp[:, 0]
        pi_all[j] = pi
    return {**out, "pi": pi_all, "grid": grid}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="TF-only checkpoint; its *_wald.pt must exist next to it")
    parser.add_argument("--wald", type=Path, default=None, help="Wald file (default: <checkpoint>_wald.pt)")
    parser.add_argument("--null_weight", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    wald_path = args.wald or args.checkpoint.with_name(args.checkpoint.stem + "_wald.pt")
    out = args.out or args.checkpoint.with_name(args.checkpoint.stem + "_eb.pt")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    wald = torch.load(wald_path, weights_only=False)
    assert list(wald["gene_names"]) == list(ckpt["gene_names"])
    assert list(wald["regulator_names"]) == list(ckpt["regulator_names"])
    effect = ckpt["state_dict"]["W"].numpy().astype(np.float64)     # a_j G_jg, genes x TFs
    eb = adaptive_shrinkage(effect, wald["se"], null_weight=args.null_weight)
    non_null = 1 - eb["pi"][:, 0]
    print(f"prior share of non-zero effects per TF: median {np.median(non_null):.3f}, "
          f"max {non_null.max():.3f}; TFs with share < 0.001: {(non_null < 1e-3).sum()} of {len(non_null)}")
    print(f"pairs with lfdr < 0.05: {int((eb['lfdr'] < 0.05).sum()):,}")
    torch.save({
        "post_mean": eb["post_mean"].astype(np.float32), "post_sd": eb["post_sd"].astype(np.float32),
        "lfdr": eb["lfdr"].astype(np.float32), "pi": eb["pi"], "grid": eb["grid"],
        "gene_names": ckpt["gene_names"], "regulator_names": ckpt["regulator_names"],
        "source": str(args.checkpoint), "null_weight": args.null_weight,
    }, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
