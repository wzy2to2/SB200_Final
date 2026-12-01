"""Compare conditional Fisher SE with direct matrix inversion on synthetic data."""
import numpy as np
import torch
from conditional_wald import information_scores


def main():
    torch.manual_seed(17)
    n, r, genes = 160, 3, 4
    A = torch.rand(n, r)
    strain = torch.arange(n) % 2
    log_s = torch.randn(n) * .2
    alpha = torch.full((genes,), .3)
    keep = torch.ones(n, genes, dtype=torch.bool)
    keep[:4, 0] = False
    G = torch.randn(r, genes) * .1
    beta = torch.tensor([[0.] * genes, [.2] * genes])
    for k in (1, 2):
        W = torch.rand(n, k) if k > 1 else torch.ones(n, 1)
        if k > 1:
            W /= W.sum(1, keepdim=True)
        P = torch.rand(k, genes) + .3
        se, z, ratio = information_scores(A, W, P, beta, log_s, strain, alpha, keep, G, chunk=2)
        assert torch.isfinite(se).all() and (ratio > 0).all()
        for g in range(genes):
            wp = W.double() @ P[:, g].double()
            mu = torch.exp(log_s.double() + wp.add(1e-8).log() + A.double() @ G[:, g].double() + beta[strain, g].double())
            w = mu / (1 + alpha[g].double() * mu) * keep[:, g]
            X = torch.cat([W.double() / (wp[:, None] + 1e-8), strain.double()[:, None], A.double()], dim=1)
            inverse = torch.linalg.inv(X.T @ (w[:, None] * X))
            expected = inverse.diag()[-r:].sqrt()
            assert torch.allclose(se[:, g], expected, rtol=2e-4, atol=1e-6)
            assert torch.allclose(z[:, g], G[:, g].double() / expected, rtol=2e-4, atol=1e-6)
    singular = A.clone()
    singular[:, 1] = singular[:, 0]
    se, _, _ = information_scores(singular, torch.ones(n, 1), torch.ones(1, genes),
                                   beta, log_s, strain, alpha, keep, G, chunk=2)
    assert torch.isnan(se).all(), 'Singular information must not produce finite scores'
    print('Conditional Fisher matches direct inversion for TF-only and sigma nuisance terms')


if __name__ == '__main__':
    main()
