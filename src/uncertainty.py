"""Wald standard errors and BH-adjusted p-values for the TF-only model's edge effects.

In the TF-only model every parameter except the fixed size factors and
dispersions belongs to one gene, so each gene is the DESeq2-style NB GLM

    log mu_ig = log s_i + c_g + b_g [cell i is LCE75] - delta_jg [cell i knocks down TF j]

with delta_jg = a_j G_jg (the exported edge weight, natural-log scale). At
the fit, the Fisher information for (c_g, b_g, delta_1g, ..., delta_Rg) is
sum_i w_ig x_i x_i^T with w_ig = mu_ig / (1 + alpha_g mu_ig). Each TF column
is non-zero only in that TF's cells, so the delta block is diagonal and the
inverse has a closed form (Woodbury):

    Var(delta_jg) = 1/T_jg + t_jg^T M_g^{-1} t_jg / T_jg^2

where T_jg = sum of w over TF j's cells, t_jg = (T_jg, T^LCE75_jg), and M_g is
the 2x2 (c, b) information minus sum_j t_jg t_jg^T / T_jg, i.e. the (c, b)
information carried by the control cells.

Run from the repo root:
    python src/uncertainty.py results/grn_tf_only.pt
writes results/grn_tf_only_wald.pt with se, z and padj (genes x TFs, float32;
padj by Benjamini-Hochberg within each TF across genes, NaN where untested).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

from data import GRNData
from model import GRN

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def model_from_checkpoint(ckpt, device="cpu"):
    """Rebuild a GRN from a train.py checkpoint."""
    p = ckpt["params"]
    n_cells, n_sigma = p["W"].shape
    model = GRN(
        n_cells, p["G"].shape[1], p["G"].shape[0], len(ckpt["strain_names"]),
        log_alpha=-p["log_theta"], P_scale=p["P_scale"], P_tilde_init=p["P"],
        sigma_sets=p["sigma_sets"] if n_sigma > 1 else None,
        batch_offset="beta" in p, a_mask=p["a_mask"],
    )
    model.load_state_dict(p)
    return model.to(device)


@torch.no_grad()
def wald_tf_only(model, data, cells, chunk=2048):
    """Wald SEs of delta_jg = a_j G_jg for a fitted TF-only model.

    Returns effect, se (genes x TFs, float64 numpy). se is inf where a TF has
    no information on a gene: no cells, or the TF's own (masked) gene.
    """
    assert model.n_sigma == 1, "the closed form needs the TF-only model"
    R, n_genes = model.G.shape[0], data.n_genes
    dev = data.counts.device
    lce = len(data.strain_names) > 1 and model.beta is not None
    S = torch.zeros(n_genes, dtype=torch.float64, device=dev)      # sum w, all cells
    SL = torch.zeros(n_genes, dtype=torch.float64, device=dev)     # sum w, LCE75 cells
    T = torch.zeros(R, n_genes, dtype=torch.float64, device=dev)   # sum w, TF j's cells
    TL = torch.zeros(R, n_genes, dtype=torch.float64, device=dev)  # sum w, TF j's LCE75 cells
    alpha = (-model.log_theta).exp().double()
    for start in range(0, len(cells), chunk):
        idx = cells[start:start + chunk]
        x, log_s, keep, pert, strain = data.batch(idx)
        mu = model.log_mu(idx, log_s, pert, strain).double().exp()
        w = mu / (1 + alpha * mu) * keep
        is_l = (strain > 0).double().unsqueeze(1)
        S += w.sum(0)
        SL += (w * is_l).sum(0)
        kd = pert >= 0
        T.index_add_(0, pert[kd], w[kd])
        TL.index_add_(0, pert[kd], (w * is_l)[kd])

    has = T > 0
    Tsafe = torch.where(has, T, torch.ones_like(T))
    # M = (c, b) information minus the part explained by the TF columns
    m11 = S - torch.where(has, T, 0).sum(0)
    if lce:
        m12 = SL - torch.where(has, TL, 0).sum(0)
        m22 = SL - torch.where(has, TL**2 / Tsafe, 0).sum(0)
        det = m11 * m22 - m12**2
        quad = (T**2 * m22 - 2 * T * TL * m12 + TL**2 * m11) / det  # t^T M^-1 t
        ok_gene = det > 1e-12 * (m11 * m22).clamp(min=1e-300)
    else:
        quad = T**2 / m11
        ok_gene = m11 > 0
    var = 1 / Tsafe + quad / Tsafe**2
    var = torch.where(has & ok_gene.unsqueeze(0), var, torch.full_like(var, np.inf))
    se = var.sqrt().T.cpu().numpy()
    effect = model.export_W().double().cpu().numpy()
    return effect, se


def wald_tf_only_bruteforce(model, data, cells, genes):
    """Same SEs by building and inverting each gene's full information matrix.
    For checking the closed form on a few genes."""
    x, log_s, keep, pert, strain = data.batch(cells)
    with torch.no_grad():
        mu = model.log_mu(cells, log_s, pert, strain).double().exp()
    alpha = (-model.log_theta).exp().double()
    w = mu / (1 + alpha * mu) * keep
    R = model.G.shape[0]
    X = torch.zeros(len(cells), 2 + R, dtype=torch.float64, device=w.device)
    X[:, 0] = 1
    X[:, 1] = (strain > 0).double()
    kd = pert >= 0
    X[kd.nonzero().squeeze(1), 2 + pert[kd]] = -1
    out = np.full((len(genes), R), np.inf)
    for n, g in enumerate(genes):
        info = (X * w[:, g:g + 1]).T @ X
        cols = torch.nonzero(info.diagonal() > 0).squeeze(1)
        inv = torch.linalg.inv(info[cols][:, cols])
        d = inv.diagonal()
        for c, v in zip(cols.tolist(), d.tolist()):
            if c >= 2:
                out[n, c - 2] = np.sqrt(v)
    return out


def bh_by_column(p):
    """Benjamini-Hochberg within each column; NaN entries are not tested."""
    padj = np.full_like(p, np.nan)
    for j in range(p.shape[1]):
        ok = np.isfinite(p[:, j])
        pv = p[ok, j]
        m = len(pv)
        if m == 0:
            continue
        order = np.argsort(pv)
        ranked = pv[order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty(m)
        out[order] = np.minimum(ranked, 1.0)
        padj[ok, j] = out
    return padj


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--adata", type=Path, default=PROJECT_ROOT / "data" / "adata_filt.h5ad")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check_genes", type=int, default=20,
                        help="compare the closed form with brute-force inversion on this many genes")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    out = args.out or args.checkpoint.with_name(args.checkpoint.stem + "_wald.pt")

    import anndata as ad
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    regulators = (PROJECT_ROOT / "data" / "tf_list.txt").read_text().split()
    data = GRNData.from_anndata(ad.read_h5ad(args.adata), regulators).to(args.device)
    assert data.gene_names == list(ckpt["gene_names"]) and data.regulator_names == list(ckpt["regulator_names"])
    assert data.n_cells == ckpt["params"]["W"].shape[0], "checkpoint was fitted on different cells"
    model = model_from_checkpoint(ckpt, args.device)
    cells = torch.as_tensor(ckpt["train_cells"], device=args.device)

    effect, se = wald_tf_only(model, data, cells)
    if args.check_genes:
        rng = np.random.default_rng(0)
        genes = np.sort(rng.choice(data.n_genes, args.check_genes, replace=False))
        brute = wald_tf_only_bruteforce(model, data, cells, genes)
        fin = np.isfinite(brute)
        assert (fin == np.isfinite(se[genes])).all(), "closed form and brute force disagree on which SEs exist"
        rel = np.abs(se[genes][fin] / brute[fin] - 1).max()
        print(f"closed form vs brute-force inverse on {len(genes)} genes: max relative difference {rel:.2e}")
        assert rel < 1e-6

    z = effect / se
    p = 2 * norm.sf(np.abs(z))
    p[~np.isfinite(se)] = np.nan
    padj = bh_by_column(p)
    n_sig = int(np.nansum(padj < 0.05))
    print(f"{int(np.isfinite(p).sum()):,} tested pairs, {n_sig:,} with padj < 0.05")
    torch.save({
        # float32 keeps the file small enough for Git; the effect is state_dict['W'] of the source checkpoint
        "se": se.astype(np.float32), "z": z.astype(np.float32), "padj": padj.astype(np.float32),
        "gene_names": ckpt["gene_names"], "regulator_names": ckpt["regulator_names"],
        "source": str(args.checkpoint),
    }, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
