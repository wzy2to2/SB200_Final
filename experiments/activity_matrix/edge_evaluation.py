"""Evaluate G on signed reference edges withheld from the prior."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from activity_model import ROOT
from conditional_wald import sha256


def evaluate(checkpoint, part, wald_path=None):
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if ckpt['config']['edge_split'] != 'split':
        raise ValueError('Independent edge evaluation requires --edge-split split')
    G = ckpt['G'].numpy()
    genes, regulators = ckpt['gene_names'], ckpt['regulator_names']
    gene_index = {g: i for i, g in enumerate(genes)}
    reg_index = {r: i for i, r in enumerate(regulators)}
    known = np.zeros_like(G, dtype=bool)
    for r, g in pd.read_csv(ROOT / 'data/tf_network.csv')[['regulator', 'target']].itertuples(index=False, name=None):
        if r in reg_index and g in gene_index:
            known[reg_index[r], gene_index[g]] = True
    positive = ckpt[f'{part}_edges'].numpy().copy()
    eligible = ~known | positive
    for j, r in enumerate(regulators):
        if r in gene_index:
            eligible[j, gene_index[r]] = False
    for gene in ('dcas9', 'tetr'):
        if gene in gene_index:
            eligible[:, gene_index[gene]] = False
    positive &= eligible
    if not positive.any():
        raise ValueError(f'No eligible {part} reference edges')
    scores = {'G': np.abs(G)}
    if wald_path is not None:
        wald = torch.load(wald_path, map_location='cpu', weights_only=False)
        if wald['source_sha256'] != sha256(checkpoint):
            raise ValueError('Wald scores do not match checkpoint')
        if wald['gene_names'] != genes or wald['regulator_names'] != regulators:
            raise ValueError('Wald score names differ from checkpoint')
        scores['conditional_z'] = np.abs(wald['z'])
    # Compare on the same candidates. Unscorable pairs rank last for both
    # scores; this retains all held-out edges in the recall denominator.
    common = eligible.copy()
    for values in scores.values():
        common &= np.isfinite(values)
    if not (positive & common).any():
        raise ValueError('No held-out edges have a score')
    metrics = {}
    for name, values in scores.items():
        y = positive[eligible]
        score = np.where(common[eligible], values[eligible], -1.0)
        selected = np.zeros_like(eligible)
        indices = np.flatnonzero(common)
        order = indices[np.argsort(-values.ravel()[indices], kind='stable')[:5000]]
        selected.ravel()[order] = True
        hits = selected & positive
        hit_count = int(hits.sum())
        metrics[name] = {
            'average_precision': float(average_precision_score(y, score)),
            'auroc': float(roc_auc_score(y, score)),
            'predictions': int(selected.sum()), 'known_hits': hit_count,
            'precision_top_5000': hit_count / int(selected.sum()) if selected.any() else None,
            'recall_top_5000': hit_count / int(positive.sum()),
            'sign_accuracy_top_5000': float((np.sign(G[hits]) == ckpt['network_signs'].numpy()[hits]).mean()) if hit_count else None,
        }
    result = {'checkpoint': str(checkpoint), 'part': part, 'positives': int(positive.sum()),
              'candidates': int(eligible.sum()), 'scorable_candidates': int(common.sum()),
              'scorable_positives': int((positive & common).sum()), 'metrics': metrics,
              'prior_fraction': ckpt['config']['prior_fraction'],
              'margin': ckpt['config'].get('margin', 0.0),
              'model': ckpt['config']['model'], 'activity_mode': ckpt['config']['activity_mode']}
    # Keep the original flat fields for run_sweep.py.
    result.update(metrics['G'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--part', choices=['validation', 'test'], required=True)
    p.add_argument('--wald', type=Path, default=None)
    args = p.parse_args()
    print(json.dumps(evaluate(args.checkpoint, args.part, args.wald), indent=2))


if __name__ == '__main__':
    main()
