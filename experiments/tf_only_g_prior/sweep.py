"""Train scalar-activity TF-only models with G direction penalties and Wald rankings."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from prior_model import PriorGRN, ROOT
from data import GRNData
from dispersion import estimate_dispersion
from train import _Stage, fit, initial_loadings
from uncertainty import wald_tf_only
sys.path.insert(0, str(ROOT / 'experiments/activity_matrix'))
from activity_model import signed_network, split_signed_edges  # noqa: E402
sys.path.insert(0, str(ROOT / 'experiments'))
from experiment_inputs import load_dispersion_inputs  # noqa: E402

MARGINS = (0.0, 0.005, 0.02, 0.05)
FRACTIONS = (1e-6, 1e-4, 1e-2)


def write_json(path, content):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(content, indent=2) + '\n')
    os.replace(temp, path)


def evaluate(z, effect, signs, edge_mask, known, genes, regulators):
    positive = edge_mask.numpy().copy()
    eligible = ~known | positive
    gene_index = {g: i for i, g in enumerate(genes)}
    for j, name in enumerate(regulators):
        if name in gene_index:
            eligible[j, gene_index[name]] = False
    for name in ('dcas9', 'tetr'):
        if name in gene_index:
            eligible[:, gene_index[name]] = False
    positive &= eligible
    score = np.abs(z.T)
    valid = eligible & np.isfinite(score)
    if not (positive & valid).any():
        raise ValueError('No scored reference edges')
    y = positive[eligible]
    values = np.where(valid[eligible], score[eligible], -1.0)
    selected = np.zeros_like(eligible)
    indices = np.flatnonzero(valid)
    order = indices[np.argsort(-score.ravel()[indices], kind='stable')[:5000]]
    selected.ravel()[order] = True
    hits = positive & selected
    count = int(hits.sum())
    signed_effect = effect.T
    return {'average_precision': float(average_precision_score(y, values)),
            'auroc': float(roc_auc_score(y, values)), 'positive_edges': int(positive.sum()),
            'candidates': int(eligible.sum()), 'scored_positive_edges': int((positive & valid).sum()),
            'scored_candidates': int(valid.sum()), 'known_hits': count,
            'precision_top_5000': count / int(selected.sum()),
            'recall_top_5000': count / int(positive.sum()),
            'sign_accuracy_top_5000': float((np.sign(signed_effect[hits]) == signs.numpy()[hits]).mean()) if count else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--size-factor', choices=['ratio', 'total'], default='ratio')
    parser.add_argument('--dispersion-from', type=Path, default=None)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--smoke', action='store_true', help='one short split fit for checking the pipeline')
    parser.add_argument('--resume', action='store_true', help='reuse compatible completed fits')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('steps must be positive')
    directory = args.run_dir.resolve()
    directory.mkdir(parents=True, exist_ok=args.resume)
    torch.manual_seed(args.seed)
    data_path = ROOT / 'data/adata_filt.h5ad'
    adata = ad.read_h5ad(data_path)
    regulators = (ROOT / 'data/tf_list.txt').read_text().split()
    data = GRNData.from_anndata(adata, regulators, size_factor=args.size_factor).to(args.device)
    obs_names = list(adata.obs_names)
    del adata
    print(f'data={data.n_cells}x{data.n_genes} TFs={data.n_regulators} device={args.device}', flush=True)
    data_hash = hashlib.sha256()
    with data_path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            data_hash.update(block)
    data_hash = data_hash.hexdigest()
    network_hash = hashlib.sha256((ROOT / 'data/tf_network.csv').read_bytes()).hexdigest()
    summary_path = directory / 'summary.json'
    if args.resume:
        previous = json.loads(summary_path.read_text())
        expected = {'data_sha256': data_hash, 'network_sha256': network_hash, 'seed': args.seed,
                    'split_seed': args.split_seed, 'size_factor': args.size_factor, 'steps': args.steps,
                    'smoke': args.smoke}
        if any(previous['config'].get(k) != v for k, v in expected.items()):
            raise ValueError('Resume settings or input files differ from the original run')
        dispersion = torch.load(directory / 'dispersion.pt', map_location='cpu', weights_only=False)
    elif args.dispersion_from:
        dispersion = load_dispersion_inputs(args.dispersion_from, data, obs_names, args.size_factor,
                                            data_path, data_hash)
        torch.save(dispersion, directory / 'dispersion.pt')
    else:
        dispersion = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control, args.device)
        torch.save(dispersion, directory / 'dispersion.pt')
    signs = signed_network(ROOT / 'data/tf_network.csv', data.gene_names, regulators)
    prior_edges, val_edges, test_edges = split_signed_edges(signs, args.split_seed)
    # Include dual edges in the known mask so they are not treated as negatives.
    import pandas as pd
    known = np.zeros(signs.shape, dtype=bool)
    gene_index = {g: i for i, g in enumerate(data.gene_names)}
    reg_index = {r: i for i, r in enumerate(regulators)}
    for r, g in pd.read_csv(ROOT / 'data/tf_network.csv')[['regulator', 'target']].itertuples(index=False, name=None):
        if r in reg_index and g in gene_index:
            known[reg_index[r], gene_index[g]] = True
    scale, init = initial_loadings(data, None, 1)
    has_cells = torch.bincount(data.pert[data.pert >= 0], minlength=data.n_regulators) > 0
    cells = torch.arange(data.n_cells, device=args.device)
    lr = {'W': .01, 'P': .01, 'a': .02, 'G': .001, 'beta': .01, 'gamma': .01, 'kappa': .01}
    grid = [(0.0, 0.0)] + [(m, f) for m in MARGINS for f in FRACTIONS]
    if args.smoke:
        grid = [(0.02, 1e-4)]
    result = {'config': vars(args).copy(), 'margins': MARGINS, 'fractions': FRACTIONS,
              'validation': [], 'selected': None, 'test': None, 'all_prior': None,
              'caveat': 'Test edges were previously inspected; results are exploratory. Wald SE ignores the G prior and norm constraints.'}
    result['config']['run_dir'] = str(directory)
    result['config']['dispersion_from'] = str(args.dispersion_from.resolve()) if args.dispersion_from else None
    result['config']['data_path'] = str(data_path)
    result['config']['network_sha256'] = network_hash
    result['config']['data_sha256'] = data_hash
    write_json(directory / 'summary.json', result)

    def run_model(margin, fraction, mask, name):
        output = directory / f'{name}.pt'
        wald_output = directory / f'{name}_wald.pt'
        if output.exists() or wald_output.exists():
            if not args.resume or not output.exists() or not wald_output.exists():
                raise FileExistsError(f'Incomplete or existing checkpoint: {output} / {wald_output}')
            saved = torch.load(output, map_location='cpu', weights_only=False)
            scores = torch.load(wald_output, map_location='cpu', weights_only=False)
            if (saved['margin'] != margin or saved['prior_fraction'] != fraction
                    or not torch.equal(saved['prior_edges'], mask)
                    or saved['observation_names'] != obs_names
                    or saved['gene_names'] != data.gene_names):
                raise ValueError(f'Incompatible checkpoint: {output}')
            print(f'REUSE {name}', flush=True)
            return saved['state_dict']['W'].numpy(), scores['z'], output
        torch.manual_seed(args.seed)
        model = PriorGRN(data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
                         torch.as_tensor(np.log(dispersion['alpha'])), scale.cpu(), init.cpu(),
                         a_mask=has_cells.cpu(), directions=signs * mask, margin=margin, seed=args.seed).to(args.device)
        with torch.no_grad():
            x, log_s, keep, pert, strain = data.batch(cells)
            nll0 = model.nll(x, model.log_mu(cells, log_s, pert, strain), keep).item()
            prior0 = model.prior_P().item()
        lam_g = fraction * nll0 / prior0 if prior0 else 0.0
        print(f'START {name} m={margin} fraction={fraction} lambda_G={lam_g:.6g}', flush=True)
        history = fit(model, data, cells, [_Stage('joint', args.steps, lr)], lam_g, log_every=100)
        if not all(np.isfinite(row['loss']) for row in history):
            raise RuntimeError(f'Non-finite loss in {name}')
        effect, se = wald_tf_only(model, data, cells)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = np.where(np.isfinite(se) & (se > 0), effect / se, np.nan)
        torch.save({'state_dict': {'W': model.export_W().cpu()},
                    'params': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'gene_names': data.gene_names, 'regulator_names': regulators, 'strain_names': data.strain_names,
                    'observation_names': obs_names, 'dispersion': dispersion, 'history': history,
                    'network_signs': signs, 'prior_edges': mask, 'validation_edges': val_edges, 'test_edges': test_edges,
                    'margin': margin, 'prior_fraction': fraction, 'lambda_G': lam_g,
                    'train_cells': np.arange(data.n_cells), 'sigma_names': ['baseline'],
                    'config': {'model': 'tf_only', 'seed': args.seed, 'size_factor': args.size_factor,
                               'margin': margin, 'prior_fraction': fraction, 'split_seed': args.split_seed,
                               'steps2': args.steps}}, output)
        torch.save({'se': se, 'z': z, 'gene_names': data.gene_names, 'regulator_names': regulators,
                    'source': str(output), 'description': 'Likelihood Fisher approximation; not calibrated p-values'},
                   wald_output)
        print(f'DONE {name} last_step={history[-1]["step"]} nll={history[-1]["nll_per_entry"]:.6f}', flush=True)
        return effect, z, output

    candidates = []
    for margin, fraction in grid:
        name = f'split_m{margin:.3f}_f{fraction:.0e}'
        effect, z, output = run_model(margin, fraction, prior_edges, name)
        score = evaluate(z, effect, signs, val_edges, known, data.gene_names, regulators)
        row = {'margin': margin, 'prior_fraction': fraction, 'checkpoint': str(output), **score}
        candidates.append(row)
        result['validation'].append(row)
        write_json(directory / 'summary.json', result)
        print('VALIDATION', json.dumps(row), flush=True)
    if args.smoke:
        print('SMOKE COMPLETE', directory, flush=True)
        return
    best = max(candidates, key=lambda row: row['average_precision'])
    result['selected'] = best
    selected = torch.load(best['checkpoint'], map_location='cpu', weights_only=False)
    selected_wald = torch.load(Path(best['checkpoint']).with_name(Path(best['checkpoint']).stem + '_wald.pt'),
                               map_location='cpu', weights_only=False)
    result['test'] = evaluate(selected_wald['z'], selected['state_dict']['W'].numpy(), signs, test_edges,
                              known, data.gene_names, regulators)
    write_json(directory / 'summary.json', result)
    print('TEST', json.dumps(result['test']), flush=True)
    if not args.smoke:
        _, _, output = run_model(best['margin'], best['prior_fraction'], signs != 0, 'all_prior_selected')
        result['all_prior'] = str(output)
        write_json(directory / 'summary.json', result)
    print('COMPLETE', directory, flush=True)


if __name__ == '__main__':
    main()
