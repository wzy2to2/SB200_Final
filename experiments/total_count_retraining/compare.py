"""Compare validation-selected ratio and total-count models on identical references."""
import argparse
from datetime import datetime
from html import escape
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from regulondb import edge_matrix


def score_metrics(values, mask, truth, k):
    known = np.isfinite(truth)
    missing = int((~np.isfinite(values) & mask).sum())
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(-np.abs(values).ravel()[idx], kind='stable')[:k]]
    pred = np.zeros(values.size, dtype=bool)
    pred[order] = True
    pred = pred.reshape(values.shape) & (np.abs(values) > 0)
    hits = pred & known
    n = int(hits.sum())
    correct = int(((truth == 0) | (np.sign(values) == truth))[hits].sum())
    directed = hits & (truth != 0)
    return {'AUPRC': float(average_precision_score(known[mask], np.abs(values[mask]))),
            'AUROC': float(roc_auc_score(known[mask], np.abs(values[mask]))),
            'precision': n / int(pred.sum()) if pred.any() else np.nan,
            'recall': n / int((known & mask).sum()),
            'sign_accuracy': correct / n if n else np.nan,
            'known_hits': n, 'correct_direction': correct, 'wrong_direction': n-correct,
            'dual_hits': int((hits & (truth == 0)).sum()),
            'directed_sign_accuracy': float((np.sign(values)[directed] == truth[directed]).mean()) if directed.any() else np.nan,
            'unscored_candidates': missing, 'predictions': int(pred.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    output = args.out_dir.resolve() if args.out_dir else run / 'comparison'
    if output.exists():
        raise FileExistsError(output)
    prepared = torch.load(run / 'inputs/dispersion_total.pt', map_location='cpu', weights_only=False)
    genes, regulators = prepared['gene_names'], prepared['regulator_names']
    ratio_scalar = ROOT / 'experiments/tf_only_g_prior/runs/scalar_prior_20261129'
    ratio_initial = ROOT / 'experiments/activity_matrix/runs/edge_holdout_20261129'
    ratio_margin = ROOT / 'experiments/activity_matrix/runs/margin_sweep_20261129'
    old_meta = json.loads((ratio_scalar / 'summary.json').read_text())
    if old_meta['config']['data_sha256'] != prepared['data_sha256']:
        raise ValueError('Ratio and total models use different input files')
    truth = edge_matrix(pd.read_csv(ROOT / 'data/tf_network.csv'), genes, regulators)
    known = np.isfinite(truth)
    full = np.ones(truth.shape, dtype=bool)
    gi = {g: i for i, g in enumerate(genes)}
    for j, r in enumerate(regulators):
        if r in gi:
            full[gi[r], j] = False
    reference = torch.load(old_meta['selected']['checkpoint'], map_location='cpu', weights_only=False)
    test_edges = reference['test_edges'].numpy().T
    heldout = full & (~known | test_edges)
    for gene in ('dcas9', 'tetr'):
        if gene in gi:
            heldout[gi[gene], :] = False
    if int((known & full).sum()) != 3621 or int((known & heldout).sum()) != 680:
        raise ValueError('Reference candidate masks differ from the earlier evaluation')
    rows = []


    def add(path, family, normalization, variant, selection='', conditional=None):
        c = torch.load(path, map_location='cpu', weights_only=False)
        if list(c['gene_names']) != genes or list(c['regulator_names']) != regulators:
            raise ValueError(f'Gene or TF order differs: {path}')
        cfg = c['config']
        if cfg.get('size_factor', 'ratio') != normalization:
            raise ValueError(f'Size-factor mismatch: {path}')
        obs = c.get('observation_names', list(c['obs'].index) if 'obs' in c else None)
        if obs is not None and list(obs) != prepared['observation_names']:
            raise ValueError(f'Observation order differs: {path}')
        if 'A' in c:
            scores = {'abs(G)': c['G'].numpy().T}
            if conditional and conditional.exists():
                w = torch.load(conditional, map_location='cpu', weights_only=False)
                if list(w['gene_names']) != genes or list(w['regulator_names']) != regulators:
                    raise ValueError(f'Conditional score labels differ: {conditional}')
                scores['abs(conditional z)'] = w['z'].T
        else:
            wald_path = path.with_name(path.stem + '_wald.pt')
            w = torch.load(wald_path, map_location='cpu', weights_only=False)
            if list(w['gene_names']) != genes or list(w['regulator_names']) != regulators:
                raise ValueError(f'Wald score labels differ: {wald_path}')
            scores = {'abs(z)': np.asarray(w['z'])}
        fraction = c.get('prior_fraction', cfg.get('prior_fraction', 0))
        prior = 'none' if fraction == 0 else ('all' if variant == 'all_prior' else 'partial')
        for scoring, values in scores.items():
            for scope, mask, k in [('full', full, 5000), ('holdout', heldout, 1000)]:
                rows.append({'family': family, 'normalization': normalization, 'variant': variant,
                             'selection': selection, 'scoring': scoring, 'prior_scope': prior,
                             'margin': c.get('margin', cfg.get('margin', 0)), 'prior_fraction': fraction,
                             'lambda_G': c.get('lambda_G'), 'checkpoint': str(path),
                             'last_logged_step': c['history'][-1]['step'], 'scope': scope, 'top_k': k,
                             **score_metrics(np.asarray(values, dtype=float), mask, truth, k)})

    for normalization, scalar, initial, margin in [
        ('ratio', ratio_scalar, ratio_initial, ratio_margin),
        ('total', run / 'scalar_tf_only_g_prior', run / 'activity_initial', run / 'activity_margin_tf_only'),
    ]:
        scalar_summary = json.loads((scalar / 'summary.json').read_text())
        selected_scalar = Path(scalar_summary['selected']['checkpoint']).name
        for path in sorted(scalar.glob('split_m*.pt')):
            if path.stem.endswith('_wald'):
                continue
            add(path, 'Scalar A TF-only + G prior', normalization, 'grid',
                'validation-selected' if path.name == selected_scalar else '')
        add(scalar / 'all_prior_selected.pt', 'Scalar A TF-only + G prior', normalization, 'all_prior', 'validation-selected')
        initial_summary = json.loads((initial / 'summary.json').read_text())
        for architecture in ('tf_only', 'sigma'):
            for mode in ('kd_zero', 'free'):
                family = f'Cell A {architecture} {mode} (m=0)'
                for setting in ('split', 'all'):
                    path = initial / f'final_{setting}_{architecture}_{mode}.pt'
                    add(path, family, normalization, 'selected' if setting == 'split' else 'all_prior',
                        'validation-selected',
                        initial / f'wald_{architecture}_{mode}.pt' if setting == 'split' else None)
        for path in sorted(initial.glob('sweep_*.pt')):
            c = torch.load(path, map_location='cpu', weights_only=False)
            add(path, f"Cell A {c['config']['model']} {c['config']['activity_mode']} (m=0)", normalization, 'screening')
        margin_summary = json.loads((margin / 'summary.json').read_text())
        selected_margin = {Path(x['checkpoint']).name for x in margin_summary['selected']}
        for path in sorted(margin.glob('split_*.pt')) + sorted(margin.glob('all_*_selected.pt')):
            c = torch.load(path, map_location='cpu', weights_only=False)
            add(path, f"Cell A tf_only {c['config']['activity_mode']} (margin grid)", normalization,
                'all_prior' if path.name.startswith('all_') else 'grid',
                'validation-selected' if path.name in selected_margin or path.name.startswith('all_') else '')

    # Fixed reference models, kept separate from newly selected experiments.
    for label, filename, normalization in [
        ('Original TF-only reference', 'grn_tf_only.pt', 'ratio'),
        ('TF-only total reference', 'grn_tf_only_total.pt', 'total'),
        ('TF on global total reference', 'grn_tf_on_global_total_rank3.pt', 'total'),
    ]:
        path = ROOT / 'results' / filename
        add(path, label, normalization, 'benchmark', 'benchmark')
        c = torch.load(path, map_location='cpu', weights_only=False)
        for scope, mask, k in [('full', full, 5000), ('holdout', heldout, 1000)]:
            rows.append({'family': label, 'normalization': normalization, 'variant': 'benchmark',
                         'selection': 'benchmark', 'scoring': 'abs(aG)', 'prior_scope': 'none',
                         'margin': 0., 'prior_fraction': 0., 'lambda_G': 0., 'checkpoint': str(path),
                         'last_logged_step': c['history'][-1]['step'], 'scope': scope, 'top_k': k,
                         **score_metrics(c['state_dict']['W'].numpy(), mask, truth, k)})
    deseq = np.zeros(truth.shape)
    ri = {r: j for j, r in enumerate(regulators)}
    for tf, target, logfc in pd.read_csv(ROOT / 'results/deseq2.csv')[['TF', 'target', 'log2FC']].itertuples(index=False, name=None):
        if tf in ri and target in gi:
            deseq[gi[target], ri[tf]] = -float(logfc)
    for scope, mask, k in [('full', full, 5000), ('holdout', heldout, 1000)]:
        rows.append({'family': 'DESeq2', 'normalization': 'external', 'variant': 'benchmark',
                     'selection': 'benchmark', 'scoring': 'abs(-log2FC)', 'prior_scope': 'none',
                     'margin': 0., 'prior_fraction': 0., 'lambda_G': 0.,
                     'checkpoint': str(ROOT / 'results/deseq2.csv'), 'last_logged_step': np.nan,
                     'scope': scope, 'top_k': k, **score_metrics(deseq, mask, truth, k)})

    results = pd.DataFrame(rows)
    selected = results.loc[(results.selection == 'validation-selected') & (results.variant != 'all_prior') &
                           ~results.scoring.str.contains('conditional')].copy()
    controls = results.loc[(results.family == 'Scalar A TF-only + G prior') & (results.variant == 'grid') &
                           (results.prior_fraction == 0)].copy()
    controls['family'] = 'Scalar A TF-only no prior (control)'
    selected = pd.concat([selected, controls], ignore_index=True)
    grid = results.loc[results.variant.isin(['grid', 'screening'])].copy()
    key = ['family', 'variant', 'scoring', 'margin', 'prior_fraction', 'scope', 'top_k']
    paired = grid.loc[grid.normalization == 'ratio'].merge(grid.loc[grid.normalization == 'total'],
                                                          on=key, how='inner', suffixes=('_ratio', '_total'), validate='one_to_one')
    for name in ('AUPRC', 'AUROC', 'precision', 'recall', 'sign_accuracy'):
        paired[name + '_change'] = paired[name + '_total'] - paired[name + '_ratio']
    output.mkdir(parents=True, exist_ok=False)
    results.to_csv(output / 'all_metrics.csv', index=False)
    selected.to_csv(output / 'validation_selected_comparison.csv', index=False)
    paired.to_csv(output / 'matched_parameter_comparison.csv', index=False)
    render(selected, results, output / 'report.html')
    print(selected[['family', 'normalization', 'margin', 'prior_fraction', 'scope', 'AUPRC', 'AUROC',
                    'precision', 'recall', 'sign_accuracy']].to_string(index=False))
    print(f'Saved {len(results)} metric rows and {len(paired)} matched pairs to {output}')


def render(selected, all_metrics, output):
    def fmt(value, percent=False):
        if not np.isfinite(value):
            return 'N/A'
        return f'{value*100:.2f}%' if percent else f'{value:.6f}'

    def table(frame):
        lines = []
        for r in frame.sort_values(['family', 'normalization']).to_dict('records'):
            lines.append('<tr>' + f'<th>{escape(r["family"])}</th><td>{r["normalization"]}</td>'
                         f'<td>{escape(r["scoring"])}</td><td>{r["margin"]:g}</td><td>{r["prior_fraction"]:g}</td>'
                         + ''.join(f'<td class="num">{fmt(r[k])}</td>' for k in ('AUPRC', 'AUROC'))
                         + ''.join(f'<td class="num">{fmt(r[k], True)}</td>' for k in ('precision', 'recall'))
                         + f'<td class="num">{fmt(r["sign_accuracy"], True)}<small>{r["correct_direction"]}/{r["known_hits"]} recalled</small></td></tr>')
        return ('<div class="scroll"><table><thead><tr><th>Model family</th><th>Size factor</th><th>Score</th><th>m</th><th>Prior fraction</th>'
                '<th>AUPRC</th><th>AUROC</th><th>Precision</th><th>Recall</th><th>Sign accuracy</th></tr></thead><tbody>'
                + ''.join(lines) + '</tbody></table></div>')
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ratio versus total-count GRN retraining</title><style>
body{{font:16px/1.5 system-ui,sans-serif;color:#172536;margin:0;background:#fff}}main{{max-width:1600px;margin:auto;padding:28px 22px}}h1{{font-size:28px}}h2{{margin-top:30px}}p{{max-width:1100px}}.scroll{{overflow-x:auto;border:1px solid #d8e0e8;margin:15px 0}}table{{border-collapse:collapse;min-width:1200px;width:100%;font-size:14px}}th,td{{padding:11px;border-bottom:1px solid #d8e0e8;text-align:left}}thead{{background:#eaf0f5}}tbody tr:nth-child(even){{background:#f5f8fa}}.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}small{{display:block;color:#516272}}a{{color:#155b8a}}.notice{{background:#edf5fa;border-left:4px solid #155b8a;padding:14px}}@media print{{table{{min-width:0;font-size:9px}}.scroll{{overflow:visible}}th,td{{padding:5px}}@page{{size:A3 landscape;margin:10mm}}}}</style></head><body><main>
<h1>Ratio versus total-count GRN retraining</h1><p>Generated {datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M %Z')}. All total-count fits use the same freshly estimated control-cell dispersion table. Gene and observation order, input-file hashes, and network masks were checked.</p>
<div class="notice">Each row uses parameters selected by validation-edge AUPRC, using Wald z for scalar activity and G for cell-level activity. Ratio and total settings can select different margins or prior strengths. For an exact parameter-matched comparison, use the matched-parameter CSV.</div>
<h2>Full reference: top 5,000</h2><p>731,910 candidates and 3,621 known edges. These reference edges include edges used in the priors. Scores are descriptive and must not be interpreted as independent generalization tests.</p>{table(selected.loc[selected.scope == 'full'])}
<h2>Held-out reference: top 1,000</h2><p>728,597 candidates and 680 test edges. Other known edges, self pairs and dcas9/tetr targets are excluded. This test split was inspected in previous experiments; results are exploratory. All cells participated in training.</p>{table(selected.loc[selected.scope == 'holdout'])}
<h2>Fixed reference models</h2><p>These are existing checkpoints evaluated on the same candidate masks. Global-program rank was informed by earlier reference-based comparisons.</p><h3>Full reference, top 5,000</h3>{table(all_metrics.loc[(all_metrics.variant == 'benchmark') & (all_metrics.scope == 'full')])}<h3>Held-out reference, top 1,000</h3>{table(all_metrics.loc[(all_metrics.variant == 'benchmark') & (all_metrics.scope == 'holdout')])}
<h2>All-prior deployment fits: full reference</h2><p>These fits use all known signed edges as prior information. Their apparent reference recovery includes training information.</p>{table(all_metrics.loc[(all_metrics.variant == 'all_prior') & (all_metrics.scope == 'full')])}
<p>Sign accuracy is correct directions among recalled known edges. Dual edges count as correct regardless of sign, preserving the original repository convention. Wald statistics ignore prior and normalization-constraint uncertainty and are ranking approximations.</p>
<h2>Downloads</h2><ul><li><a href="validation_selected_comparison.csv">Validation-selected models</a></li><li><a href="matched_parameter_comparison.csv">Parameter-matched ratio/total comparisons and changes</a></li><li><a href="all_metrics.csv">All parameter, normalization and scoring results</a></li></ul>
</main></body></html>'''
    Path(output).write_text(html, encoding='utf-8')


if __name__ == '__main__':
    main()
