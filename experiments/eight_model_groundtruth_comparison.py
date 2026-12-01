"""Compare eight saved models against the full and held-out reference network."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluate import auprc, auroc, precision, recall, sign_accuracy  # noqa: E402
from regulondb import edge_matrix  # noqa: E402
from render_grn_report import render_report  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    scalar_root = ROOT / 'experiments/tf_only_g_prior/runs/scalar_prior_20261129'
    margin_root = ROOT / 'experiments/activity_matrix/runs/margin_sweep_20261129'
    scalar_summary = json.loads((scalar_root / 'summary.json').read_text())
    margin_summary = json.loads((margin_root / 'summary.json').read_text())
    scalar_path = Path(scalar_summary['selected']['checkpoint'])
    margin_paths = {r['activity_mode']: Path(r['checkpoint']) for r in margin_summary['selected']}
    reference = torch.load(scalar_path, map_location='cpu', weights_only=False)
    genes, regulators = reference['gene_names'], reference['regulator_names']
    gene_index = {g: i for i, g in enumerate(genes)}
    reg_index = {r: j for j, r in enumerate(regulators)}
    network = pd.read_csv(ROOT / 'data/tf_network.csv')
    truth = edge_matrix(network, genes, regulators)
    full_allowed = np.ones(truth.shape, dtype=bool)
    for j, regulator in enumerate(regulators):
        if regulator in gene_index:
            full_allowed[gene_index[regulator], j] = False
    test_edges = reference['test_edges'].numpy().T.copy()
    if test_edges.shape != truth.shape:
        raise ValueError('Unexpected test edge dimensions')
    for path in margin_paths.values():
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        if not np.array_equal(ckpt['test_edges'].numpy().T, test_edges):
            raise ValueError(f'Edge split differs: {path}')
    heldout_allowed = full_allowed & (~np.isfinite(truth) | test_edges)
    for name in ('dcas9', 'tetr'):
        if name in gene_index:
            heldout_allowed[gene_index[name], :] = False
    if int((np.isfinite(truth) & heldout_allowed).sum()) != 680:
        raise ValueError('Unexpected number of held-out test edges')

    def checkpoint(path):
        c = torch.load(path, map_location='cpu', weights_only=False)
        if c['gene_names'] != genes or c['regulator_names'] != regulators:
            raise ValueError(f'Gene/TF order differs: {path}')
        return c

    def effect(path):
        return checkpoint(path)['state_dict']['W'].numpy()

    def wald(path):
        w = torch.load(path, map_location='cpu', weights_only=False)
        if list(w['gene_names']) != genes or list(w['regulator_names']) != regulators:
            raise ValueError(f'Wald gene/TF order differs: {path}')
        return np.nan_to_num(np.asarray(w['z'], dtype=float), nan=0., posinf=0., neginf=0.)

    deseq = np.zeros(truth.shape)
    for tf, target, logfc in pd.read_csv(ROOT / 'results/deseq2.csv')[['TF', 'target', 'log2FC']].itertuples(index=False, name=None):
        if tf in reg_index and target in gene_index:
            deseq[gene_index[target], reg_index[tf]] = -float(logfc)
    total = ROOT / 'results/grn_tf_only_total.pt'
    global_model = ROOT / 'results/grn_tf_on_global_total_rank3.pt'
    scalar_wald = scalar_path.with_name(scalar_path.stem + '_wald.pt')
    models = [
        ('DESeq2', '|-log2FC|', deseq),
        ('TF only total', '|aG|', effect(total)),
        ('TF only total Wald', '|z|', wald(total.with_name(total.stem + '_wald.pt'))),
        ('TF only + global prior', '|aG|', effect(global_model)),
        ('TF on global total Wald', '|z|', wald(global_model.with_name(global_model.stem + '_wald.pt'))),
        ('TF only + G prior Wald', '|z|', wald(scalar_wald)),
        ('A (KD=0) + prior', '|G|', checkpoint(margin_paths['kd_zero'])['G'].numpy().T),
        ('A (free) + prior', '|G|', checkpoint(margin_paths['free'])['G'].numpy().T),
    ]

    audit_rows = []
    provenance = {
        'DESeq2': {'checkpoint': 'results/deseq2.csv', 'size_factor': 'external DESeq2 workflow'},
        'TF only total': {'checkpoint': str(total.relative_to(ROOT)), 'size_factor': 'total'},
        'TF only total Wald': {'checkpoint': str(total.relative_to(ROOT)), 'size_factor': 'total'},
        'TF only + global prior': {'checkpoint': str(global_model.relative_to(ROOT)), 'size_factor': 'total', 'program_rank': 3},
        'TF on global total Wald': {'checkpoint': str(global_model.relative_to(ROOT)), 'size_factor': 'total', 'program_rank': 3},
        'TF only + G prior Wald': {'checkpoint': str(scalar_path.relative_to(ROOT)), 'size_factor': 'ratio',
                                   'margin': scalar_summary['selected']['margin'], 'prior_fraction': scalar_summary['selected']['prior_fraction']},
    }
    for mode, label in [('kd_zero', 'A (KD=0) + prior'), ('free', 'A (free) + prior')]:
        config = checkpoint(margin_paths[mode])['config']
        provenance[label] = {'checkpoint': str(margin_paths[mode].relative_to(ROOT)), 'size_factor': config['size_factor'],
                             'margin': config['margin'], 'prior_fraction': config['prior_fraction']}

    def calculate(allowed, k, scope):
        rows = []
        for name, ranking, values in models:
            if values.shape != truth.shape or not np.isfinite(values).all():
                raise ValueError(f'Invalid score matrix for {name}')
            known = np.isfinite(truth) & allowed
            # Match evaluate.py: select top k by absolute value, discard exact zeros.
            indices = np.flatnonzero(allowed)
            top = indices[np.argsort(-np.abs(values).ravel()[indices], kind='stable')[:k]]
            selected = np.zeros(truth.size, dtype=bool)
            selected[top] = True
            selected = selected.reshape(truth.shape) & (np.abs(values) > 0)
            hits = int((selected & known).sum())
            # Independently select and join recalled edges by name to audit signs.
            candidate_index = np.flatnonzero(allowed)
            ranked = pd.DataFrame({'flat_index': candidate_index,
                                   'magnitude': np.abs(values).ravel()[candidate_index]})
            ranked = ranked.sort_values('magnitude', ascending=False, kind='stable').head(k)
            ranked = ranked.loc[ranked['magnitude'] > 0]
            gene_rows, tf_cols = np.unravel_index(ranked['flat_index'].to_numpy(), truth.shape)
            called = pd.DataFrame({'regulator': np.asarray(regulators)[tf_cols],
                                   'target': np.asarray(genes)[gene_rows],
                                   'signed_score': values[gene_rows, tf_cols]})
            recovered = called.merge(network[['regulator', 'target', 'function']],
                                      how='inner', on=['regulator', 'target'], validate='one_to_one')
            recovered['predicted_sign'] = np.sign(recovered['signed_score']).astype(int)
            recovered['is_dual'] = recovered['function'] == 0
            recovered['direction_correct'] = recovered['is_dual'] | (recovered['predicted_sign'] == recovered['function'])
            recovered['model'] = name
            recovered['scope'] = scope
            audit_rows.append(recovered)
            correct = int(recovered['direction_correct'].sum())
            incorrect = len(recovered) - correct
            sign = sign_accuracy(values, allowed, truth, top_k=k)
            assert hits == len(recovered), f'Recalled-edge count disagrees for {name}'
            assert np.isclose(sign, correct / hits, atol=1e-12) if hits else np.isnan(sign)
            rows.append({'model': name, 'ranking': ranking, 'AUPRC': auprc(values, allowed, truth)[0],
                         'AUROC': auroc(values, allowed, truth)[0],
                         'precision': precision(values, allowed, truth, top_k=k),
                         'recall': recall(values, allowed, truth, top_k=k),
                         'sign_accuracy': sign, 'correct_direction': correct, 'incorrect_direction': incorrect,
                         'dual_hits': int(recovered['is_dual'].sum()),
                         'known_hits': hits, 'predictions': int(selected.sum())})
        result = pd.DataFrame(rows).sort_values('AUPRC', ascending=False, kind='stable').reset_index(drop=True)
        result.insert(0, 'rank_AUPRC', np.arange(1, len(result) + 1))
        return result

    full, holdout = calculate(full_allowed, 5000, 'full'), calculate(heldout_allowed, 1000, 'holdout')
    full.to_csv(args.out_dir / 'full_network_top5000.csv', index=False)
    holdout.to_csv(args.out_dir / 'heldout_network_top1000.csv', index=False)
    audit = pd.concat(audit_rows, ignore_index=True)
    audit.to_csv(args.out_dir / 'recovered_edge_direction_audit.csv', index=False)
    audit.loc[~audit['direction_correct']].to_csv(args.out_dir / 'wrong_direction_edges.csv', index=False)
    (args.out_dir / 'model_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    render_report(full, holdout, audit, provenance, args.out_dir / 'report.html')
    print('Full network', int(full_allowed.sum()), 'candidates,', int((np.isfinite(truth) & full_allowed).sum()), 'known edges')
    print(full.to_string(index=False))
    print('\nHeld-out network', int(heldout_allowed.sum()), 'candidates,', int((np.isfinite(truth) & heldout_allowed).sum()), 'known edges')
    print(holdout.to_string(index=False))
    print('\nSaved:', args.out_dir)


if __name__ == '__main__':
    main()
