"""Diagnostics for an activity-baseline checkpoint against the scalar TF-only fit.

Reports, per checkpoint: per-TF correlation of G with the scalar model's G
(results/grn_tf_only_total.pt), mean activity in control / other-KD / own-KD
cells, the within-control coefficient of variation of A, and the share of A
variance that lies between perturbation conditions. Prints one JSON line.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def as_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def main(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    scalar = torch.load(ROOT / 'results/grn_tf_only_total.pt', map_location='cpu', weights_only=False)
    if list(scalar['regulator_names']) != list(ckpt['regulator_names']):
        raise ValueError('regulator order differs from the scalar checkpoint')
    G, Gs, A = as_np(ckpt['G']), as_np(scalar['state_dict']['W']).T, as_np(ckpt['A'])
    target = ckpt['obs']['target'].astype(str).to_numpy()
    control = target == 'nontargeting'
    corr = [np.corrcoef(G[j], Gs[j])[0, 1] for j in range(G.shape[0])]
    rows = []
    for j, name in enumerate(ckpt['regulator_names']):
        own = target == name
        if not own.any():
            continue
        other = ~own & ~control
        rows.append((A[control, j].mean(), A[other, j].mean(), A[own, j].mean(),
                     A[control, j].std() / (A[control, j].mean() + 1e-9)))
    rows = np.median(np.array(rows), axis=0)
    conditions = np.unique(target)
    between = np.var(np.stack([A[target == c].mean(0) for c in conditions]), axis=0).sum()
    out = {'checkpoint': str(path), 'activity_penalty': ckpt['config'].get('activity_penalty'),
           'corr_G_scalar_median': float(np.nanmedian(corr)),
           'corr_G_scalar_q25': float(np.nanpercentile(corr, 25)),
           'corr_G_scalar_q75': float(np.nanpercentile(corr, 75)),
           'A_control': float(rows[0]), 'A_other_kd': float(rows[1]), 'A_own_kd': float(rows[2]),
           'A_control_cv': float(rows[3]),
           'A_between_condition_share': float(between / A.var(0).sum())}
    print(json.dumps(out))


if __name__ == '__main__':
    for p in sys.argv[1:]:
        main(Path(p))
