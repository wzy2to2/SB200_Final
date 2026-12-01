"""Train the experimental activity-matrix GRN on an existing GPU allocation."""
import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import torch

from activity_model import ActivityGRN, ROOT, signed_network, split_signed_edges
sys.path.insert(0, str(ROOT / 'src'))
from data import GRNData  # noqa: E402
from train import initial_loadings, sigma_sets_from_csv  # noqa: E402
sys.path.insert(0, str(ROOT / 'experiments'))
from experiment_inputs import load_dispersion_inputs  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['tf_only', 'sigma'], required=True)
    p.add_argument('--activity-mode', choices=['free', 'kd_zero'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--edge-split', choices=['all', 'split'], default='all')
    p.add_argument('--split-seed', type=int, default=42)
    p.add_argument('--patience', type=int, default=200)
    p.add_argument('--prior-fraction', type=float, default=0.01,
                   help='initial G penalty as a fraction of the initial NLL')
    p.add_argument('--margin', type=float, default=0.0,
                   help='minimum desired signed G value for known directed edges')
    p.add_argument('--sigma-fraction', type=float, default=0.1)
    p.add_argument('--w-level', choices=['cell', 'perturbation'], default='perturbation')
    p.add_argument('--size-factor', choices=['ratio', 'total'], default='ratio')
    p.add_argument('--dispersion-from', type=Path, default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if (args.steps < 1 or args.patience < 1 or not np.isfinite(args.margin) or args.margin < 0
            or not np.isfinite(args.prior_fraction) or args.prior_fraction < 0
            or not np.isfinite(args.sigma_fraction) or args.sigma_fraction < 0):
        p.error('steps must be positive; margin and prior fractions must be finite and nonnegative')
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.manual_seed(args.seed)
    adata = ad.read_h5ad(ROOT / 'data/adata_filt.h5ad')
    names = (ROOT / 'data/tf_list.txt').read_text().split()
    metadata = adata.obs[[c for c in ['target', 'batch', 'spacer'] if c in adata.obs]].copy()
    data = GRNData.from_anndata(adata, names, size_factor=args.size_factor).to(args.device)
    del adata
    if args.dispersion_from:
        source = args.dispersion_from.resolve()
        dispersion = load_dispersion_inputs(source, data, metadata.index, args.size_factor,
                                            ROOT / 'data/adata_filt.h5ad')
        source_cells = data.n_cells
    else:
        source = ROOT / ('results/grn_tf_only_total.pt' if args.size_factor == 'total' else 'results/grn_tf_only.pt')
        checkpoint = torch.load(source, map_location='cpu', weights_only=False)
        if list(checkpoint['gene_names']) != data.gene_names or list(checkpoint['regulator_names']) != names:
            raise ValueError('Dispersion checkpoint gene or regulator order differs from data')
        if checkpoint['config'].get('size_factor', 'ratio') != args.size_factor:
            raise ValueError('Dispersion checkpoint uses another size factor')
        source_cells = checkpoint['params']['W'].shape[0]
        dispersion = checkpoint['dispersion']
    if source_cells != data.n_cells:
        print(f'WARNING: dispersion checkpoint has {source_cells} cells; '
              f'input has {data.n_cells}. Verify control cells match before comparing results.', flush=True)
    alpha = dispersion['alpha']
    signs = signed_network(ROOT / 'data/tf_network.csv', data.gene_names, names)
    train_edges, val_edges, test_edges = split_signed_edges(signs, args.split_seed)
    if args.edge_split == 'all':
        train_edges = signs != 0
        val_edges = torch.zeros_like(train_edges)
        test_edges = torch.zeros_like(train_edges)
    prior_signs = signs * train_edges
    sets, sigma_names = (sigma_sets_from_csv(ROOT / 'data/sigma_factor_program.csv', data.gene_names)
                         if args.model == 'sigma' else (None, ['baseline']))
    scale, init = initial_loadings(data, sets, len(sigma_names))
    groups = (data.pert + 1).cpu() if args.model == 'sigma' and args.w_level == 'perturbation' else None
    model = ActivityGRN(data.n_cells, data.n_genes, data.n_regulators, len(data.strain_names),
                        torch.as_tensor(np.log(alpha)), scale.cpu(), init.cpu(), sigma_sets=sets,
                        cell_group=groups, pert=data.pert.cpu(), signs=prior_signs,
                        activity_mode=args.activity_mode, seed=args.seed, margin=args.margin).to(args.device)
    cells = torch.arange(data.n_cells, device=args.device)
    x, log_s, keep, pert, strain = data.batch(cells)
    with torch.no_grad():
        initial_nll = model.nll(x, model.log_mu(cells, log_s, pert, strain), keep).item()
        initial_g = model.prior_G().item()
        initial_sigma = model.prior_P().item()
    lam_g = args.prior_fraction * initial_nll / initial_g if initial_g else 0.0
    # Match src/train.py: normalize by the number of annotated sigma pairs.
    lam_sigma = args.sigma_fraction * initial_nll / int(sets.sum()) if sets is not None and sets.any() else 0.0
    print(f'cells={data.n_cells} genes={data.n_genes} TFs={data.n_regulators} device={args.device}', flush=True)
    print(f'margin={args.margin} signed_edges prior={int(train_edges.sum())} validation={int(val_edges.sum())} '
          f'test={int(test_edges.sum())} lambda_G={lam_g:.6g} lambda_sigma={lam_sigma:.6g}', flush=True)
    opt = torch.optim.Adam([{'params': [model.P], 'lr': .003},
                            {'params': [model.A], 'lr': .02},
                            {'params': [model.G], 'lr': .001},
                            {'params': [model.beta], 'lr': .01},
                            *([{'params': [model.W], 'lr': .01}] if model.n_sigma > 1 else [])])
    entries = int(keep.sum())
    history, losses = [], []
    decays, last_decay = 0, 0
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        nll = model.nll(x, model.log_mu(cells, log_s, pert, strain), keep)
        prior_g, prior_sigma = model.prior_G(), model.prior_P()
        loss = (nll + lam_g * prior_g + lam_sigma * prior_sigma) / entries
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at step {step}')
        loss.backward()
        opt.step()
        model.project_()
        if step % 100 == 0 or step == args.steps - 1:
            record = dict(step=step, loss=loss.item(), nll_per_entry=nll.item()/entries,
                          prior_G=prior_g.item(), prior_sigma=prior_sigma.item())
            history.append(record)
            print(json.dumps(record), flush=True)
        losses.append(loss.item())
        window = args.patience
        if step - last_decay > window and min(losses[:-window]) - min(losses[-window:]) < 1e-5 * abs(loss.item()):
            if decays == 5:
                print(f'Stopped at step {step} after {decays} learning-rate reductions', flush=True)
                break
            for group in opt.param_groups:
                group['lr'] /= 2
            decays += 1
            last_decay = step
            print(f'Learning-rate reduction {decays} at step {step}', flush=True)
    activity, obs = model.export_TF_activity(metadata, names, 'all')
    means = model.export_TF_activity(metadata, names, 'mean')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': {'W': model.export_G().T.contiguous()}, 'G': model.export_G(),
                'A': torch.from_numpy(activity.to_numpy().copy()), 'obs': obs,
                'activity_mean': means, 'gene_names': data.gene_names, 'regulator_names': names,
                'params': model.state_dict(), 'config': vars(args), 'history': history,
                'lambda_G': lam_g, 'lambda_sigma': lam_sigma,
                'network_signs': signs, 'prior_edges': train_edges,
                'validation_edges': val_edges, 'test_edges': test_edges,
                'dispersion_source': str(source), 'dispersion_source_cells': source_cells,
                'sigma_names': sigma_names}, args.out)
    print(f'Saved {args.out}', flush=True)


if __name__ == '__main__':
    main()
