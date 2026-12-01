"""Re-evaluate saved models against all reference edges using report conventions."""
import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from regulondb import edge_matrix  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    adata = ad.read_h5ad(ROOT / 'data/adata_filt.h5ad', backed='r')
    genes = list(adata.var_names.astype(str))
    regulators = (ROOT / 'data/tf_list.txt').read_text().split()
    adata.file.close()
    network = pd.read_csv(ROOT / 'data/tf_network.csv')
    truth = edge_matrix(network, genes, regulators)
    allowed = np.ones(truth.shape, dtype=bool)
    gene_index = {g: i for i, g in enumerate(genes)}
    reg_index = {r: j for j, r in enumerate(regulators)}
    for j, name in enumerate(regulators):
        if name in gene_index:
            allowed[gene_index[name], j] = False
    known = np.isfinite(truth) & allowed
    rows = []

    def assess(name, weights, *, score_type, prior, checkpoint, selected='', margin=None,
               fraction=None, n_cells=None, notes=''):
        weights = np.asarray(weights, dtype=float)
        if weights.shape != truth.shape:
            raise ValueError(f'{name}: unexpected shape {weights.shape}')
        missing = int((~np.isfinite(weights) & allowed).sum())
        weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
        y = known[allowed]
        score = np.abs(weights[allowed])
        indices = np.flatnonzero(allowed)
        ranked = indices[np.argsort(-np.abs(weights).ravel()[indices], kind='stable')[:5000]]
        chosen = np.zeros(truth.shape, dtype=bool)
        chosen.ravel()[ranked] = True
        chosen &= np.abs(weights) > 0
        hits = chosen & known
        directed = hits & (truth != 0)
        direction_matches = np.sign(weights) == truth
        n_hits, n_directed, n_chosen = int(hits.sum()), int(directed.sum()), int(chosen.sum())
        rows.append(dict(name=name, score_type=score_type, prior=prior, selected=selected,
                         margin=margin, prior_fraction=fraction, n_cells=n_cells, notes=notes,
                         average_precision=average_precision_score(y, score),
                         auroc=roc_auc_score(y, score), precision_top_5000=n_hits/n_chosen,
                         recall_top_5000=n_hits/int(known.sum()),
                         sign_accuracy_report=float(((truth[hits] == 0) | direction_matches[hits]).mean()) if n_hits else np.nan,
                         sign_accuracy_directed=float(direction_matches[directed].mean()) if n_directed else np.nan,
                         predicted=n_chosen, known_hits=n_hits, known_directed=n_directed,
                         known_dual=n_hits-n_directed, unscored_candidates=missing,
                         checkpoint=str(Path(checkpoint).relative_to(ROOT)) if checkpoint else 'results/deseq2.csv'))
        print(name, score_type, f'AP={rows[-1]["average_precision"]:.5f}', flush=True)

    def load(path):
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if list(ckpt['gene_names']) != genes or list(ckpt['regulator_names']) != regulators:
            raise ValueError(f'Gene/TF names or order differ: {path}')
        return ckpt

    # Match the comparison notebook's representation of DESeq2 and LASSO.
    deseq = pd.read_csv(ROOT / 'results/deseq2.csv')
    matrix = np.zeros(truth.shape)
    for tf, target, logfc in deseq[['TF', 'target', 'log2FC']].itertuples(index=False, name=None):
        if tf in reg_index and target in gene_index:
            matrix[gene_index[target], reg_index[tf]] = -float(logfc)
    assess('DESeq2', matrix, score_type='-log2FC', prior='none', checkpoint=None)

    for name, filename, score_type in [
        ('LASSO', 'grn_lasso.pt', 'effect'),
        ('Original TF-only', 'grn_tf_only.pt', 'effect'),
        ('Original Sigma + TF', 'grn_sigma.pt', 'effect'),
        ('TF-only total count', 'grn_tf_only_total.pt', 'effect'),
        ('TF-only global program', 'grn_tf_on_global_total_rank3.pt', 'effect'),
    ]:
        path = ROOT / 'results' / filename
        ckpt = load(path)
        weight = ckpt['state_dict']['W'].detach().cpu().numpy().copy()
        if 'mask' in ckpt['state_dict']:
            weight *= ckpt['state_dict']['mask'].detach().cpu().numpy()
        note = 'Global-program rank was informed by reference-based evaluation.' if 'global program' in name else ''
        assess(name, weight, score_type=score_type, prior='none', checkpoint=path, notes=note)
        wald_path = path.with_name(path.stem + '_wald.pt')
        if wald_path.exists():
            w = torch.load(wald_path, map_location='cpu', weights_only=False)
            if list(w['gene_names']) != genes or list(w['regulator_names']) != regulators:
                raise ValueError(f'Wald names differ: {wald_path}')
            assess(name, w['z'], score_type='Wald z', prior='none', checkpoint=path, notes=note)

    scalar = ROOT / 'experiments/tf_only_g_prior/runs/scalar_prior_20261129'
    summary = json.loads((scalar / 'summary.json').read_text())
    selected = Path(summary['selected']['checkpoint']).name
    for path in sorted(scalar.glob('split_m*.pt')):
        if path.stem.endswith('_wald'):
            continue
        c = load(path)
        w = torch.load(path.with_name(path.stem + '_wald.pt'), map_location='cpu', weights_only=False)
        if list(w['gene_names']) != genes or list(w['regulator_names']) != regulators:
            raise ValueError(f'Wald names differ: {path}')
        assess('Scalar A + G prior', w['z'], score_type='Wald z',
               prior='none' if c['prior_fraction'] == 0 else 'partial', checkpoint=path,
               selected='validation-selected' if path.name == selected else '',
               margin=c['margin'], fraction=c['prior_fraction'], n_cells=len(c['observation_names']))
    path = scalar / 'all_prior_selected.pt'
    c = load(path)
    w = torch.load(path.with_name(path.stem + '_wald.pt'), map_location='cpu', weights_only=False)
    assess('Scalar A + G prior', w['z'], score_type='Wald z', prior='all', checkpoint=path,
           selected='validation-selected', margin=c['margin'], fraction=c['prior_fraction'],
           n_cells=len(c['observation_names']))

    activity_root = ROOT / 'experiments/activity_matrix'
    old = activity_root / 'runs/edge_holdout_20261129'
    for architecture in ('tf_only', 'sigma'):
        for mode in ('kd_zero', 'free'):
            for edge_set in ('split', 'all'):
                path = old / f'final_{edge_set}_{architecture}_{mode}.pt'
                c = load(path)
                label = f'Cell A {architecture} {mode}'
                prior = 'partial' if edge_set == 'split' else 'all'
                assess(label, c['G'].numpy().T, score_type='G', prior=prior, checkpoint=path,
                       selected='validation-selected', margin=0.0,
                       fraction=c['config']['prior_fraction'], n_cells=len(c['obs']))
                if edge_set == 'split':
                    wald_path = old / f'wald_{architecture}_{mode}.pt'
                    w = torch.load(wald_path, map_location='cpu', weights_only=False)
                    if list(w['gene_names']) != genes or list(w['regulator_names']) != regulators:
                        raise ValueError(f'Wald names differ: {wald_path}')
                    assess(label, w['z'].T, score_type='conditional Wald z', prior=prior, checkpoint=path,
                           selected='validation-selected', margin=0.0,
                           fraction=c['config']['prior_fraction'], n_cells=len(c['obs']),
                           notes='Conditional z ignores uncertainty in A/W, constraints and prior.')
    for path in sorted(old.glob('sweep_*.pt')):
        c = load(path)
        cfg = c['config']
        assess(f"Cell A {cfg['model']} {cfg['activity_mode']} (sweep)", c['G'].numpy().T,
               score_type='G', prior='none' if cfg['prior_fraction'] == 0 else 'partial',
               checkpoint=path, margin=0.0, fraction=cfg['prior_fraction'], n_cells=len(c['obs']))

    margin_root = activity_root / 'runs/margin_sweep_20261129'
    margin_summary = json.loads((margin_root / 'summary.json').read_text())
    selected_paths = {Path(x['checkpoint']).name for x in margin_summary['selected']}
    for path in sorted(margin_root.glob('split_*.pt')) + sorted(margin_root.glob('all_*_selected.pt')):
        c = load(path)
        cfg = c['config']
        prior = 'none' if cfg['prior_fraction'] == 0 else ('all' if cfg['edge_split'] == 'all' else 'partial')
        assess(f"Cell A tf_only {cfg['activity_mode']} (margin)", c['G'].numpy().T,
               score_type='G', prior=prior, checkpoint=path,
               selected='validation-selected' if path.name in selected_paths or cfg['edge_split'] == 'all' else '',
               margin=cfg['margin'], fraction=cfg['prior_fraction'], n_cells=len(c['obs']))

    # These prototype checkpoints were deleted on 1 Dec 2026; full_network_comparison_20261129.csv keeps their rows.
    for filename in ('tf_kd_zero.pt', 'tf_free.pt', 'sigma_kd_zero.pt', 'sigma_free.pt'):
        path = activity_root / 'runs/prototype_20261129' / filename
        c = load(path)
        cfg = c['config']
        assess(f"Cell A {cfg['model']} {cfg['activity_mode']} (old debug)", c['G'].numpy().T,
               score_type='G', prior='all', checkpoint=path, margin=0.0,
               fraction=cfg['prior_fraction'], n_cells=len(c['obs']),
               notes='Older debug dataset lacks 55 rspr cells; 500 training steps.')
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f'Saved {len(result)} rows; {int(allowed.sum())} candidates, {int(known.sum())} known edges to {args.out}')


if __name__ == '__main__':
    main()
