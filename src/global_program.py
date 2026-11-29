"""Robust low-rank "global response" shared across knockdowns, from a TF-only fit.

For TF j and gene g, r_jg = -a_j G_jg is the log fold change of g in TF j's
knockdown cells relative to controls, with Wald standard error se_jg. A few TFs
(e.g. RacR, IscR) change hundreds of genes, and some genes respond to many
knockdowns. This fits

    r ~ U H,   U: (n_TFs x k) knockdown strengths,  H: (k x n_genes) shared programs,

by iteratively reweighted alternating least squares with weights 1/se^2 and a
Huber down-weighting of entries whose residual exceeds `huber` standard errors,
so large TF-specific responses do not define the shared programs.

The result is written as a per-group offset for train.py --offset_from: row 0
(controls) is 0 and row j + 1 is (U H)_j, so TF effects refitted on top
measure each knockdown's response beyond the shared programs.

Run from the repo root:
    python src/global_program.py results/grn_tf_only.pt --rank 1 --out results/global_program_rank1.pt
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def robust_low_rank(r, se, rank=1, huber=3.0, iters=100, seed=0):
    """Weighted Huber rank-k factorization r ~ U @ H. Entries with se = inf are ignored.

    Returns U (R x k), H (k x G) with unit-norm rows of H, and the final
    per-entry robustness weights (1 = not down-weighted)."""
    w = np.where(np.isfinite(se) & (se > 0), 1.0 / np.square(se, where=np.isfinite(se), out=np.ones_like(se)), 0.0)
    r = np.where(w > 0, r, 0.0)
    z = np.clip(r * np.sqrt(w), -5, 5)
    u_svd, s, vt = np.linalg.svd(z, full_matrices=False)
    U = u_svd[:, :rank] * s[:rank]
    H = vt[:rank]
    rob = np.ones_like(r)
    ridge = 1e-8
    for _ in range(iters):
        wt = w * rob
        # H given U: per gene, (U^T W_g U) h_g = U^T W_g r_g
        A = np.einsum("jk,jg,jl->gkl", U, wt, U) + ridge * np.eye(rank)
        b = np.einsum("jk,jg,jg->gk", U, wt, r)
        H = np.linalg.solve(A, b[..., None])[..., 0].T
        # U given H: per TF, (H W_j H^T) u_j = H W_j r_j
        A = np.einsum("kg,jg,lg->jkl", H, wt, H) + ridge * np.eye(rank)
        b = np.einsum("kg,jg,jg->jk", H, wt, r)
        U = np.linalg.solve(A, b[..., None])[..., 0]
        resid = np.abs(r - U @ H) * np.sqrt(w)
        rob = np.where(resid > huber, huber / np.maximum(resid, 1e-12), 1.0)
    norms = np.linalg.norm(H, axis=1, keepdims=True)
    return U * norms.T, H / norms, rob


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="TF-only checkpoint; its *_wald.pt must exist next to it")
    parser.add_argument("--rank", type=int, default=1)
    parser.add_argument("--huber", type=float, default=3.0, help="down-weight residuals beyond this many SEs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    wald = torch.load(args.checkpoint.with_name(args.checkpoint.stem + "_wald.pt"), weights_only=False)
    genes, regs = list(ckpt["gene_names"]), list(ckpt["regulator_names"])
    assert list(wald["gene_names"]) == genes and list(wald["regulator_names"]) == regs
    r = -ckpt["state_dict"]["W"].numpy().astype(np.float64).T       # (TFs x genes) log FC, knockdown vs control
    se = wald["se"].astype(np.float64).T
    U, H, rob = robust_low_rank(r, se, rank=args.rank, huber=args.huber)

    fit = U @ H
    w = np.where(np.isfinite(se), 1 / np.where(np.isfinite(se), se, 1) ** 2, 0)
    explained = 1 - (w * (r - fit) ** 2).sum() / (w * np.where(w > 0, r, 0) ** 2).sum()
    group_offset = np.vstack([np.zeros((1, len(genes))), fit])       # row 0 = controls
    print(f"rank {args.rank}: precision-weighted share of TF-only responses explained {explained:.1%}; "
          f"entries down-weighted by Huber {np.mean(rob < 1):.1%}")
    for c in range(args.rank):
        top = np.argsort(-np.abs(H[c]))[:15]
        strong = np.argsort(-np.abs(U[:, c]))[:8]
        print(f"  program {c + 1}: top genes {', '.join(genes[i] for i in top)}")
        print(f"             strongest knockdowns {', '.join(f'{regs[j]}({U[j, c]:+.2f})' for j in strong)}")
    torch.save({
        "group_offset": torch.tensor(group_offset, dtype=torch.float32),
        "U": U, "H": H, "robust_weight": rob.astype(np.float32),
        "gene_names": genes, "regulator_names": regs,
        "explained": explained, "config": {k: str(v) for k, v in vars(args).items()},
        "source_config": ckpt["config"],  # train.py --offset_from checks size_factor / depth_slope against it
    }, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
