"""Estimate one control-derived dispersion table for the total-count experiments."""
import argparse
import sys
from pathlib import Path

import anndata as ad
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from data import GRNData
from dispersion import estimate_dispersion
from experiment_inputs import file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    path = ROOT / 'data/adata_filt.h5ad'
    adata = ad.read_h5ad(path)
    regulators = (ROOT / 'data/tf_list.txt').read_text().split()
    observations = list(adata.obs_names)
    data = GRNData.from_anndata(adata, regulators, size_factor='total').to('cuda')
    print(f'Data: {data.n_cells} cells x {data.n_genes} genes; size_factor=total', flush=True)
    dispersion = estimate_dispersion(data.counts, data.log_s, data.strain, data.is_control, 'cuda')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'dispersion': dispersion, 'size_factor': 'total', 'gene_names': data.gene_names,
                'regulator_names': regulators, 'observation_names': observations,
                'data_sha256': file_sha256(path),
                'network_sha256': file_sha256(ROOT / 'data/tf_network.csv')}, args.out)
    print(f'Saved {args.out}; trend={dispersion["trend_coef"]}', flush=True)


if __name__ == '__main__':
    main()
