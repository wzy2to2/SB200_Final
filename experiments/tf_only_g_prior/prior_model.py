"""Directional G prior for the existing scalar-activity GRN."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from model import GRN  # noqa: E402


class PriorGRN(GRN):
    """Keep the original TF-only GRN and expose the G penalty to src.fit.

    `src.train.fit` multiplies prior_P by its lam_sigma argument. In this
    experiment the model has one baseline component and no sigma prior, so
    prior_P returns the directional G penalty and that argument is lambda_G.
    The signed prior is not stored in state_dict, preserving compatibility
    with the original GRN and uncertainty.py; checkpoints store it separately.
    """
    def __init__(self, *args, directions, margin=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        if directions.shape != self.G.shape or not torch.isin(directions, torch.tensor([-1., 0., 1.])).all():
            raise ValueError('directions must match G and contain -1, 0 or 1')
        if not np.isfinite(margin) or margin < 0:
            raise ValueError('margin must be finite and nonnegative')
        self.register_buffer('directions', directions.float(), persistent=False)
        self.margin = float(margin)

    def prior_P(self):
        signs = self.directions
        return (torch.relu(self.margin - signs * self.G).square() * (signs != 0)).sum()
