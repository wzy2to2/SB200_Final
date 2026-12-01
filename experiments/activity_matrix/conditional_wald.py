"""Approximate conditional Wald scores for an activity-matrix checkpoint.

Treat fitted A and W as fixed, with gene-specific P and strain as nuisance
parameters. Ignore uncertainty in A, W, dispersion, size factors, the G row
norm constraints and the directional penalty. This is an exploratory ranking,
not a calibrated p-value or FDR procedure.
"""
import argparse
import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import torch

from activity_model import ROOT
from data import GRNData


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def information_scores(A, W, P, beta, log_s, strain, alpha, keep, G, chunk=16, min_eigenvalue=1e-6,
                       center_activity=False):
    """Conditional Fisher SE, z and scaled information eigenvalue per gene.

    P is on the count scale. Gene-specific W / (W P) columns describe P
    nuisance derivatives, alongside strain dummies and the TF activity columns.
    Rank checks are performed on the diagonally scaled information matrix.

    center_activity subtracts each activity column's mean in the design only (mu
    is unchanged). The constant column lies in the span of the P nuisance
    columns (sum_k P_kg W_ik / wp_ig = 1), so the G standard errors are
    mathematically identical; it only fixes conditioning when A is nearly
    constant across cells, e.g. under a strong activity penalty.
    """
    device, dtype = A.device, A.dtype
    n_cells, n_tfs = A.shape
    n_genes, n_sigma = G.shape[1], W.shape[1]
    strain_cols = torch.nn.functional.one_hot(strain, beta.shape[0])[:, 1:].to(dtype)
    design_A = A - A.mean(dim=0, keepdim=True) if center_activity else A
    base = torch.cat([strain_cols, design_A], dim=1)
    n_nuisance = n_sigma + strain_cols.shape[1]
    n_params = n_nuisance + n_tfs
    se = torch.full((n_tfs, n_genes), float('nan'), dtype=torch.float64, device=device)
    smallest = torch.full((n_genes,), float('nan'), dtype=torch.float64, device=device)
    for start in range(0, n_genes, chunk):
        stop = min(start + chunk, n_genes)
        wp = W @ P[:, start:stop]
        mu = torch.exp(log_s[:, None] + torch.log(wp + 1e-8) + A @ G[:, start:stop]
                       + beta[strain, start:stop])
        weights = mu / (1 + mu * alpha[start:stop]) * keep[:, start:stop]
        # (genes, cells, parameters): d log(mu) / d(P, beta, G).
        loadings = W.unsqueeze(0) / (wp.T.unsqueeze(2) + 1e-8)
        design = torch.cat([loadings, base.unsqueeze(0).expand(stop-start, -1, -1)], dim=2)
        design.mul_(weights.T.sqrt().unsqueeze(2))
        info = torch.bmm(design.transpose(1, 2), design).double()
        diagonal = info.diagonal(dim1=1, dim2=2)
        positive = (diagonal > 0).all(dim=1) & torch.isfinite(info).all(dim=(1, 2))
        scales = diagonal.clamp(min=1e-300).sqrt()
        scaled = info / scales.unsqueeze(1) / scales.unsqueeze(2)
        for k in torch.nonzero(positive).flatten().tolist():
            matrix = scaled[k]
            eig = torch.linalg.eigvalsh(matrix)
            smallest[start+k] = eig[0] / eig[-1]
            if eig[0] <= min_eigenvalue * eig[-1]:
                continue
            chol, status = torch.linalg.cholesky_ex(matrix)
            if int(status) != 0:
                continue
            diag_inverse = torch.cholesky_inverse(chol).diagonal()
            variance = diag_inverse / scales[k].square()
            se[:, start+k] = variance[n_nuisance:].sqrt()
        print(f'genes {stop}/{n_genes}', flush=True)
    return se, G.double() / se, smallest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--adata', type=Path, default=ROOT / 'data/adata_filt.h5ad')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--chunk', type=int, default=16)
    parser.add_argument('--min-eigenvalue', type=float, default=1e-6)
    parser.add_argument('--center-activity', action='store_true',
                        help='mean-center activity columns in the design (same SE, better conditioning)')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.chunk < 1 or not 0 < args.min_eigenvalue < 1:
        parser.error('chunk must be positive and min-eigenvalue must lie between 0 and 1')
    torch.backends.cuda.matmul.allow_tf32 = False
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    adata = ad.read_h5ad(args.adata)
    if not adata.obs_names.equals(ckpt['obs'].index):
        raise ValueError('Observation IDs or order differ from the checkpoint')
    for key in ('target', 'batch'):
        if not adata.obs[key].astype(str).equals(ckpt['obs'][key].astype(str)):
            raise ValueError(f'Observation metadata {key} differs from the checkpoint')
    if list(adata.var_names) != ckpt['gene_names']:
        raise ValueError('Gene names or order differ from checkpoint')
    data = GRNData.from_anndata(adata, ckpt['regulator_names'], size_factor=ckpt['config']['size_factor']).to(args.device)
    del adata
    params = ckpt['params']
    def tensor(value):
        return value.to(args.device, dtype=torch.float32)
    activity = tensor(ckpt['A'])
    W = tensor(params['W'])
    if 'cell_group' in params:
        W = W[params['cell_group'].to(args.device)]
    G = tensor(ckpt['G'])
    P = tensor(params['P']) * tensor(params['P_scale'])
    beta = tensor(params['beta'])
    alpha = tensor((-params['log_theta']).exp())
    keep = data.keep_mask(torch.arange(data.n_cells, device=args.device))
    se, z, eigenvalues = information_scores(activity, W, P, beta, data.log_s, data.strain,
                                             alpha, keep, G, args.chunk, args.min_eigenvalue,
                                             args.center_activity)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'se': se.cpu().numpy(), 'z': z.cpu().numpy(),
                'min_relative_eigenvalue': eigenvalues.cpu().numpy(),
                'gene_names': ckpt['gene_names'], 'regulator_names': ckpt['regulator_names'],
                'source_sha256': sha256(args.checkpoint), 'source': str(args.checkpoint),
                'min_eigenvalue': args.min_eigenvalue, 'center_activity': args.center_activity,
                'description': 'Conditional Fisher approximation; no calibrated p-values'}, args.out)
    print(f'Saved {args.out}; {torch.isfinite(se).sum().item()} finite scores', flush=True)


if __name__ == '__main__':
    main()
