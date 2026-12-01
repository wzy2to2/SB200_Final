"""TF activities with a shared baseline and constrained cell deviations."""
import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'activity_matrix'))
from activity_model import ActivityGRN  # noqa: E402


class BaselineActivityGRN(ActivityGRN):
    """Use A = a + delta, with nonnegative activities and direct KD zeros."""

    def __init__(self, *args, **kwargs):
        if kwargs.get('activity_mode') != 'kd_zero':
            raise ValueError('BaselineActivityGRN requires activity_mode=kd_zero')
        super().__init__(*args, **kwargs)
        del self.A
        self.a.requires_grad_(True)
        self.delta = nn.Parameter(torch.zeros(len(self.perturbations), len(self.a)))
        self.project_()

    def activities(self):
        activity = self.a.unsqueeze(0) + self.delta
        mask = torch.ones_like(activity)
        rows = torch.nonzero(self.perturbations >= 0).flatten()
        mask[rows, self.perturbations[rows]] = 0
        return activity * mask

    def log_mu(self, idx, log_s, pert, strain):
        rows = idx if self.cell_group is None else self.cell_group[idx]
        out = log_s[:, None] + torch.log(self.W[rows] @ self.loadings() + self.eps)
        out = out + self.activities()[idx] @ self.G
        if self.beta is not None:
            out = out + self.beta[strain]
        return out

    def prior_activity(self):
        """Gaussian penalty on deviations, excluding direct KD entries."""
        mask = torch.ones_like(self.delta, dtype=torch.bool)
        rows = torch.nonzero(self.perturbations >= 0).flatten()
        mask[rows, self.perturbations[rows]] = False
        return self.delta[mask].square().mean()

    @torch.no_grad()
    def project_(self):
        super().project_()
        if hasattr(self, 'delta'):
            self.delta.copy_(torch.maximum(self.delta, -self.a.unsqueeze(0)))
            rows = torch.nonzero(self.perturbations >= 0).flatten()
            targets = self.perturbations[rows]
            self.delta[rows, targets] = -self.a[targets]

    @torch.no_grad()
    def export_TF_activity(self, metadata, regulator_names, mode='all', group_keys=('target',)):
        if len(metadata) != len(self.perturbations) or not metadata.index.is_unique:
            raise ValueError('metadata must contain one uniquely indexed row per observation')
        activity = pd.DataFrame(self.activities().cpu().numpy(), index=metadata.index,
                                columns=regulator_names)
        if mode == 'all':
            return activity, metadata.copy()
        if mode == 'mean':
            if not set(group_keys).issubset(metadata.columns):
                raise ValueError('grouping columns missing from metadata')
            if metadata[list(group_keys)].isna().any().any():
                raise ValueError('grouping metadata contain missing values')
            return activity.groupby([metadata[k] for k in group_keys], observed=True, sort=True).mean()
        raise ValueError('mode must be all or mean')
