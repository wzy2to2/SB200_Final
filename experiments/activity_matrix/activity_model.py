"""Experimental observation-level TF activities using the shared GRN components."""
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from model import GRN  # noqa: E402


def signed_network(path, gene_names, regulator_names):
    """Return TF-by-gene signed directions; zero means no direction prior."""
    edges = pd.read_csv(path)
    if not {'regulator', 'target', 'function'}.issubset(edges.columns):
        raise ValueError('Network must contain regulator, target and function columns')
    if not edges['function'].isin([-1, 0, 1]).all():
        raise ValueError('Network functions must be -1, 0 or 1')
    if edges.duplicated(['regulator', 'target']).any():
        raise ValueError('Duplicate regulator-target pairs require explicit resolution')
    genes = {g: i for i, g in enumerate(gene_names)}
    regulators = {r: j for j, r in enumerate(regulator_names)}
    signs = torch.zeros(len(regulators), len(genes))
    for r, g, sign in edges[['regulator', 'target', 'function']].itertuples(index=False, name=None):
        if r in regulators and g in genes:
            signs[regulators[r], genes[g]] = sign
    return signs


def split_signed_edges(signs, seed=0):
    """Split signed edges within each TF into prior, validation, and test sets.

    Each TF retains a prior edge. A TF with two edges contributes its other
    edge to either validation or test; single-edge TFs remain in the prior.
    """
    rng = np.random.default_rng(seed)
    train = torch.zeros_like(signs, dtype=torch.bool)
    validation = torch.zeros_like(train)
    test = torch.zeros_like(train)
    for j in range(signs.shape[0]):
        genes = np.flatnonzero(signs[j].numpy() != 0)
        rng.shuffle(genes)
        n = len(genes)
        if n >= 3:
            n_val = max(1, round(n * 0.2))
            n_test = max(1, round(n * 0.2))
            if n_val + n_test >= n:
                n_test = n - n_val - 1
        elif n == 2:
            n_val = int(rng.integers(2))
            n_test = 1 - n_val
        else:
            n_val = n_test = 0
        validation[j, genes[:n_val]] = True
        test[j, genes[n_val:n_val + n_test]] = True
        train[j, genes[n_val + n_test:]] = True
    return train, validation, test


class ActivityGRN(GRN):
    """GRN with per-observation activities and a signed-edge penalty."""
    def __init__(self, *args, pert, signs, activity_mode, seed=0, margin=0.0, **kwargs):
        if activity_mode not in ('free', 'kd_zero'):
            raise ValueError('activity_mode must be free or kd_zero')
        if not np.isfinite(margin) or margin < 0:
            raise ValueError('margin must be finite and nonnegative')
        super().__init__(*args, seed=seed, **kwargs)
        self.a.requires_grad_(False)
        generator = torch.Generator().manual_seed(seed + 1)
        self.A = nn.Parameter(0.1 + 0.02 * torch.rand(len(pert), self.G.shape[0], generator=generator))
        self.register_buffer('perturbations', pert.long().cpu())
        if signs.shape != self.G.shape or not torch.isin(signs, torch.tensor([-1., 0., 1.])).all():
            raise ValueError('signs must match G and contain only -1, 0, 1')
        self.register_buffer('directions', signs.float())
        self.activity_mode = activity_mode
        self.margin = float(margin)
        self.project_()

    def log_mu(self, idx, log_s, pert, strain):
        rows = idx if self.cell_group is None else self.cell_group[idx]
        out = log_s[:, None] + torch.log(self.W[rows] @ self.loadings() + self.eps)
        out = out + self.A[idx] @ self.G
        if self.beta is not None:
            out = out + self.beta[strain]
        return out

    def prior_G(self):
        known = self.directions != 0
        return torch.relu(self.margin - self.directions[known] * self.G[known]).square().sum()

    @torch.no_grad()
    def project_(self):
        super().project_()
        if hasattr(self, 'A'):
            self.A.clamp_(min=0)
            if self.activity_mode == 'kd_zero':
                cells = torch.nonzero(self.perturbations >= 0).flatten()
                self.A[cells, self.perturbations[cells]] = 0

    @torch.no_grad()
    def export_G(self):
        return self.G.detach().cpu().clone()

    @torch.no_grad()
    def export_TF_activity(self, metadata, regulator_names, mode='all', group_keys=('target',)):
        if len(metadata) != self.A.shape[0] or not metadata.index.is_unique:
            raise ValueError('metadata must contain one uniquely indexed row per observation')
        activity = pd.DataFrame(self.A.detach().cpu().numpy(), index=metadata.index, columns=regulator_names)
        if mode == 'all':
            return activity, metadata.copy()
        if mode == 'mean':
            if not set(group_keys).issubset(metadata.columns):
                raise ValueError('grouping columns missing from metadata')
            if metadata[list(group_keys)].isna().any().any():
                raise ValueError('grouping metadata contain missing values')
            return activity.groupby([metadata[k] for k in group_keys], observed=True, sort=True).mean()
        raise ValueError('mode must be all or mean')
