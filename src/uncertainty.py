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

where T_jg = sum of w over TF j's cells, t_jg is the sum of w times the
per-gene nuisance columns over TF j's cells, and M_g is the nuisance
information minus sum_j t_jg t_jg^T / T_jg (mostly the control cells'). The
nuisance columns are the intercept, the strain indicator and, for models with
a depth slope (gamma_g log s_i), the log size factor.

Run from the repo root:
    python src/uncertainty.py results/grn_tf_only.pt
writes results/grn_tf_only_wald.pt with se, z and padj (genes x TFs, float32;
padj by Benjamini-Hochberg within each TF across genes, NaN where untested).

The model-based SE treats every cell as an independent replicate. Each TF has
about 5 guides of different strength, so
    python src/uncertainty.py results/grn_tf_only.pt --cluster_key spacer
writes results/grn_tf_only_wald_spacer.pt with cluster-robust (sandwich) SEs
clustered by guide, p-values from t with (guides - 1) df, and z the normal
quantile of that p, so ranking by |z| ranks by p.

Models with cell-level activity (train.py --activity free / kd_zero /
baseline) get conditional Wald scores instead (wald_conditional): the fitted
activities A and sigma mixes W are held fixed, and each gene is a NB GLM in
(P_kg, strain offset, depth slope, G_1g..G_Rg) with covariates A_ij. se and z
refer to G (z = G / se; its sign is the sign of the edge weight). They ignore
the uncertainty in A, W, dispersion, the unit-norm constraint on G and the G
prior, so they are a ranking score: no p-values are written.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from data import GRNData
from model import GRN

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def model_from_checkpoint(ckpt, device="cpu"):
    """Rebuild a GRN from a train.py checkpoint."""
    p = ckpt["params"]
    n_rows, n_sigma = p["W"].shape
    n_cells = len(p["cell_group"]) if "cell_group" in p else n_rows
    model = GRN(
        n_cells, p["G"].shape[1], p["G"].shape[0], len(ckpt["strain_names"]),
        log_alpha=-p["log_theta"], P_scale=p["P_scale"], P_tilde_init=p["P"],
        sigma_sets=p["sigma_sets"] if n_sigma > 1 else None,
        batch_offset="beta" in p, a_mask=p["a_mask"],
        cell_group=p.get("cell_group"), group_offset=p.get("group_offset"),
        depth_slope="gamma" in p, guide=p.get("guide"), guide_tf=p.get("guide_tf"),
        guide_seen=p.get("guide_seen"),
        activity=ckpt.get("config", {}).get("activity", "scalar"), pert=p.get("perturbations"),
        directions=p.get("directions"), margin=ckpt.get("config", {}).get("margin", 0.0),
    )
    model.load_state_dict(p)
    return model.to(device)


def _nuisance(model, data, log_s, strain):
    """Per-cell columns of the per-gene nuisance parameters: intercept, strain
    (if the model has a strain offset), log size factor (if it has a depth slope)."""
    cols = [torch.ones_like(log_s, dtype=torch.float64)]
    if model.beta is not None and len(data.strain_names) > 1:
        cols.append((strain > 0).double())
    if model.gamma is not None:
        cols.append(log_s.double())
    return torch.stack(cols, dim=1)


@torch.no_grad()
def _accumulate(model, data, cells, cluster=None, n_clusters=0, chunk=2048):
    """Per-gene information blocks and, if `cluster` is given, per-cluster score sums.

    A (genes, q, q): nuisance information; B (TFs, genes, q): sum of w * nuisance
    columns over each TF's cells; T (TFs, genes): sum of w over each TF's cells.
    SN (clusters, genes, q), Rc (clusters, genes): per-cluster sums of r * nuisance
    columns and of r, where r = (x - mu) / (1 + alpha mu) is the per-cell score
    of log mu."""
    R, n_genes = model.G.shape[0], data.n_genes
    dev = data.counts.device
    alpha = (-model.log_theta).exp().double()
    out = {"T": torch.zeros(R, n_genes, dtype=torch.float64, device=dev)}
    for start in range(0, len(cells), chunk):
        idx = cells[start:start + chunk]
        x, log_s, keep, pert, strain = data.batch(idx)
        mu = model.log_mu(idx, log_s, pert, strain).double().exp()
        w = mu / (1 + alpha * mu) * keep
        N = _nuisance(model, data, log_s, strain)                    # (cells, q)
        kw = model.kd_weight(idx, pert).double()                      # TF column is -kw (kappa, or 1)
        q = N.shape[1]
        if "A" not in out:
            out["A"] = torch.zeros(n_genes, q, q, dtype=torch.float64, device=dev)
            out["B"] = torch.zeros(R, n_genes, q, dtype=torch.float64, device=dev)
            if cluster is not None:
                out["SN"] = torch.zeros(n_clusters, n_genes, q, dtype=torch.float64, device=dev)
                out["Rc"] = torch.zeros(n_clusters, n_genes, dtype=torch.float64, device=dev)
        out["A"] += torch.einsum("ig,ia,ib->gab", w, N, N)
        kd = pert >= 0
        wk = w * kw.unsqueeze(1)
        out["T"].index_add_(0, pert[kd], (wk * kw.unsqueeze(1))[kd])
        out["B"].index_add_(0, pert[kd], wk[kd].unsqueeze(2) * N[kd].unsqueeze(1))
        if cluster is not None:
            r = (x.double() - mu) / (1 + alpha * mu) * keep
            cl = cluster[idx]
            out["SN"].index_add_(0, cl, r.unsqueeze(2) * N.unsqueeze(1))
            out["Rc"].index_add_(0, cl, r * torch.where(kd, kw, torch.ones_like(kw)).unsqueeze(1))
    return out


@torch.no_grad()
def wald_tf_only(model, data, cells, cluster=None, chunk=2048):
    """Wald SEs of delta_jg = a_j G_jg for a fitted TF-only model.

    Returns effect, se (genes x TFs, float64 numpy). se is inf where a TF has
    no information on a gene: no cells, or the TF's own (masked) gene.

    With `cluster` (per-cell cluster ids, e.g. the guide; each cluster within
    one perturbation group), also returns the cluster-robust (sandwich) SE
        Var(delta_j) = l_j^T (sum_c S_c S_c^T) l_j,   l_j = column j of I^-1,
    with S_c the score summed over cluster c, scaled by G_j / (G_j - 1) for
    TF j's G_j clusters, and G_j. se_cluster is inf where G_j < 2.
    """
    assert model.n_sigma == 1, "the closed form needs the TF-only model"
    dev = data.counts.device
    n_clusters = 0
    if cluster is not None:
        cluster = torch.as_tensor(cluster, device=dev).long()
        n_clusters = int(cluster.max()) + 1
    acc = _accumulate(model, data, cells, cluster, n_clusters, chunk)
    A, B, T = acc["A"], acc["B"], acc["T"]
    R = T.shape[0]

    has = T > 0
    inv_T = torch.where(has, 1 / torch.where(has, T, torch.ones_like(T)), torch.zeros_like(T))
    # Schur complement: nuisance information left after the TF columns (control cells, mostly)
    M = A - torch.einsum("jga,jgb,jg->gab", B, B, inv_T)
    eig = torch.linalg.eigvalsh(M)
    ok_gene = eig[:, 0] > 1e-10 * eig[:, -1].clamp(min=1e-300)
    M = torch.where(ok_gene[:, None, None], M, torch.eye(M.shape[1], dtype=M.dtype, device=dev))
    sol = torch.linalg.solve(M.unsqueeze(0).expand(R, -1, -1, -1), B.unsqueeze(-1)).squeeze(-1)  # M^-1 b_j
    quad = (B * sol).sum(-1)                                           # b^T M^-1 b
    var = inv_T + quad * inv_T**2
    valid = has & ok_gene.unsqueeze(0)
    var = torch.where(valid, var, torch.full_like(var, np.inf))
    se = var.sqrt().T.cpu().numpy()
    effect = model.export_W().double().cpu().numpy()
    if cluster is None:
        return effect, se

    # Which perturbation group each cluster belongs to (-1 = controls).
    pert_all = data.pert.to(dev)
    c_tf = torch.full((n_clusters,), -2, dtype=torch.long, device=dev)
    c_tf[cluster[cells]] = pert_all[cells]
    check = torch.zeros(n_clusters, dtype=torch.bool, device=dev)
    check[cluster[cells]] = True
    assert (c_tf[cluster[cells]] == pert_all[cells]).all(), "a cluster spans several perturbation groups"
    used = check.nonzero().squeeze(1)
    c_tf, SN, Rc = c_tf[used], acc["SN"][used], acc["Rc"][used]
    kd = c_tf >= 0
    k = c_tf.clamp(min=0)
    # Column j of I^-1: nuisance part v_j = M^-1 b_j / T_j; TF-k part 1[k=j]/T_j + b_k^T v_j / T_k.
    # So l_j^T S_c = v_j^T St_c - 1[c in TF j] Rc_c / T_j with St_c = SN_c - (b_k / T_k) Rc_c.
    v = sol * inv_T.unsqueeze(-1)                                      # (R, genes, q)
    St = SN - torch.where(kd[:, None, None], B[k] * inv_T[k].unsqueeze(-1) * Rc.unsqueeze(-1),
                          torch.zeros_like(SN))
    Q = torch.einsum("cga,cgb->gab", St, St)
    Pj = torch.zeros_like(B).index_add_(0, k[kd], St[kd] * Rc[kd].unsqueeze(-1))
    Uj = torch.zeros_like(T).index_add_(0, k[kd], Rc[kd] ** 2)
    var_c = (torch.einsum("jga,gab,jgb->jg", v, Q, v) - 2 * (v * Pj).sum(-1) * inv_T + Uj * inv_T**2)
    n_cl = torch.bincount(k[kd], minlength=R).double()
    var_c = var_c * torch.where(n_cl > 1, n_cl / (n_cl - 1).clamp(min=1), torch.zeros_like(n_cl)).unsqueeze(1)
    var_c = torch.where(valid & (n_cl > 1).unsqueeze(1), var_c.clamp(min=0), torch.full_like(var_c, np.inf))
    return effect, se, var_c.sqrt().T.cpu().numpy(), n_cl.long().cpu().numpy()


@torch.no_grad()
def wald_conditional(model, data, cells, chunk=16, min_eigenvalue=1e-6):
    """Conditional Wald SE and z of G for a model with cell-level activity.

    Holds A and W at their fitted values. Per gene, the design columns are
    d log mu / d P_kg = W_ik / (W P)_ig, the strain dummies, log s_i (with a
    depth slope) and the activities A_ij, mean-centred: the constant column
    lies in the span of the P columns (sum_k P_kg W_ik / (W P)_ig = 1), so
    centring leaves the G standard errors unchanged and only fixes the
    conditioning when A is nearly constant across cells.
    TFs whose activity is constant across the cells (e.g. no knockdown
    cells, A = 0) are left out of the design and get NaN, as do genes whose
    scaled information has relative smallest eigenvalue <= min_eigenvalue. Returns se, z (genes x TFs, float64 numpy) and
    the per-gene relative smallest eigenvalue.
    """
    assert model.activity != "scalar", "use wald_tf_only for scalar activity"
    x, log_s, keep, pert, strain = data.batch(cells)
    rows = cells if model.cell_group is None else model.cell_group[cells]
    W = model.W[rows]
    P = model.loadings()
    A = model.activities(cells)
    G = model.G
    alpha = (-model.log_theta).exp()
    mu = model.log_mu(cells, log_s, pert, strain).exp()
    cols = []
    if model.beta is not None:
        cols.append(torch.nn.functional.one_hot(strain, model.beta.shape[0])[:, 1:].to(A.dtype))
    if model.gamma is not None:
        cols.append(log_s.unsqueeze(1))
    n_shared = sum(c.shape[1] for c in cols)
    centred = A - A.mean(dim=0, keepdim=True)
    varying = centred.abs().amax(dim=0) > 1e-8 * A.abs().amax().clamp(min=1e-30)
    base = torch.cat(cols + [centred[:, varying]], dim=1)
    n_tfs, n_genes = G.shape
    n_nuisance = model.n_sigma + n_shared
    se = torch.full((n_tfs, n_genes), float("nan"), dtype=torch.float64, device=A.device)
    smallest = torch.full((n_genes,), float("nan"), dtype=torch.float64, device=A.device)
    for start in range(0, n_genes, chunk):
        stop = min(start + chunk, n_genes)
        wp = W @ P[:, start:stop]
        weights = mu[:, start:stop] / (1 + mu[:, start:stop] * alpha[start:stop]) * keep[:, start:stop]
        loadings = W.unsqueeze(0) / (wp.T.unsqueeze(2) + model.eps)   # (genes, cells, K)
        design = torch.cat([loadings, base.unsqueeze(0).expand(stop - start, -1, -1)], dim=2)
        design = design * weights.T.sqrt().unsqueeze(2)
        info = torch.bmm(design.transpose(1, 2), design).double()
        diagonal = info.diagonal(dim1=1, dim2=2)
        positive = (diagonal > 0).all(dim=1) & torch.isfinite(info).all(dim=(1, 2))
        scales = diagonal.clamp(min=1e-300).sqrt()
        scaled = info / scales.unsqueeze(1) / scales.unsqueeze(2)
        for k in torch.nonzero(positive).flatten().tolist():
            eig = torch.linalg.eigvalsh(scaled[k])
            smallest[start + k] = eig[0] / eig[-1]
            if eig[0] <= min_eigenvalue * eig[-1]:
                continue
            chol, status = torch.linalg.cholesky_ex(scaled[k])
            if int(status) != 0:
                continue
            variance = torch.cholesky_inverse(chol).diagonal() / scales[k].square()
            se[varying, start + k] = variance[n_nuisance:].sqrt()
    z = G.double() / se
    return se.T.cpu().numpy(), z.T.cpu().numpy(), smallest.cpu().numpy()


def wald_tf_only_bruteforce(model, data, cells, genes, cluster=None):
    """Same SEs by building and inverting each gene's full information matrix.
    For checking the closed form on a few genes. With `cluster`, returns the
    unscaled cluster-robust sandwich SEs instead."""
    x, log_s, keep, pert, strain = data.batch(cells)
    with torch.no_grad():
        mu = model.log_mu(cells, log_s, pert, strain).double().exp()
    alpha = (-model.log_theta).exp().double()
    w = mu / (1 + alpha * mu) * keep
    r = (x.double() - mu) / (1 + alpha * mu) * keep
    R = model.G.shape[0]
    N = _nuisance(model, data, log_s, strain)
    q = N.shape[1]
    X = torch.zeros(len(cells), q + R, dtype=torch.float64, device=w.device)
    X[:, :q] = N
    kd = pert >= 0
    X[kd.nonzero().squeeze(1), q + pert[kd]] = -model.kd_weight(cells, pert)[kd].double()
    if cluster is not None:
        cl = torch.as_tensor(cluster, device=w.device).long()[cells]
        cl = torch.unique(cl, return_inverse=True)[1]
    out = np.full((len(genes), R), np.inf)
    for n, g in enumerate(genes):
        info = (X * w[:, g:g + 1]).T @ X
        cols = torch.nonzero(info.diagonal() > 0).squeeze(1)
        inv = torch.linalg.inv(info[cols][:, cols])
        if cluster is None:
            d = inv.diagonal()
        else:
            S = torch.zeros(int(cl.max()) + 1, len(cols), dtype=torch.float64, device=w.device)
            S.index_add_(0, cl, X[:, cols] * r[:, g:g + 1])
            d = (inv @ S.T @ S @ inv).diagonal()
        for c, v in zip(cols.tolist(), d.tolist()):
            if c >= q:
                out[n, c - q] = np.sqrt(v)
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
    parser.add_argument("--regulators", type=Path, default=PROJECT_ROOT / "data" / "tf_list.txt",
                        help="perturbation targets modeled as regulators (one per line)")
    parser.add_argument("--adata", type=Path, default=PROJECT_ROOT / "data" / "adata_filt.h5ad")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check_genes", type=int, default=20,
                        help="compare the closed form with brute-force inversion on this many genes")
    parser.add_argument("--cluster_key", default=None,
                        help="obs column to cluster by (e.g. spacer): cluster-robust SEs, written to "
                             "<checkpoint>_wald_<key>.pt with p-values from t with (clusters - 1) df")
    parser.add_argument("--chunk", type=int, default=16,
                        help="genes per batch for the conditional Wald of cell-level activity models")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    suffix = f"_wald_{args.cluster_key}.pt" if args.cluster_key else "_wald.pt"
    out = args.out or args.checkpoint.with_name(args.checkpoint.stem + suffix)

    import anndata as ad
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    regulators = args.regulators.read_text().split()
    size_factor = ckpt["config"].get("size_factor", "ratio")    # older checkpoints used median of ratios
    adata = ad.read_h5ad(args.adata)
    data = GRNData.from_anndata(adata, regulators, size_factor=size_factor).to(args.device)
    cluster = None
    if args.cluster_key:
        assert len(adata) == data.n_cells, "cluster ids must align with the model's cells"
        cluster = pd.factorize(adata.obs[args.cluster_key].astype(str))[0]
    del adata
    assert data.gene_names == list(ckpt["gene_names"]) and data.regulator_names == list(ckpt["regulator_names"])
    params = ckpt["params"]
    assert data.n_cells == (len(params["cell_group"]) if "cell_group" in params else params["W"].shape[0]), \
        "checkpoint was fitted on different cells"
    model = model_from_checkpoint(ckpt, args.device)
    cells = torch.as_tensor(ckpt["train_cells"], device=args.device)
    if model.activity != "scalar":
        assert cluster is None, "--cluster_key is only implemented for scalar activity"
        torch.backends.cuda.matmul.allow_tf32 = False
        se, z, smallest = wald_conditional(model, data, cells, chunk=args.chunk)
        print(f"conditional Wald ({model.activity} activity): {int(np.isfinite(se).sum()):,} scored pairs; "
              f"genes with a usable information matrix {int(np.isfinite(se).any(1).sum())}/{data.n_genes}")
        torch.save({"se": se.astype(np.float32), "z": z.astype(np.float32),
                    "min_relative_eigenvalue": smallest.astype(np.float32),
                    "gene_names": ckpt["gene_names"], "regulator_names": ckpt["regulator_names"],
                    "source": str(args.checkpoint), "method": "conditional",
                    "description": "conditional on fitted A and W; z = G / se; ranking score, no p-values"}, out)
        print(f"wrote {out}")
        return

    if cluster is None:
        effect, se = wald_tf_only(model, data, cells)
    else:
        effect, se_model, se, n_cl = wald_tf_only(model, data, cells, cluster=cluster)
    if args.check_genes:
        rng = np.random.default_rng(0)
        genes = np.sort(rng.choice(data.n_genes, args.check_genes, replace=False))
        brute = wald_tf_only_bruteforce(model, data, cells, genes, cluster=cluster)
        mine = se[genes]
        if cluster is not None:  # brute force is unscaled; drop TFs with < 2 clusters
            keep_tf = n_cl > 1
            brute, mine = brute[:, keep_tf], mine[:, keep_tf] / np.sqrt(n_cl[keep_tf] / (n_cl[keep_tf] - 1))
        fin = np.isfinite(brute)
        assert (fin == np.isfinite(mine)).all(), "closed form and brute force disagree on which SEs exist"
        rel = np.abs(mine[fin] / brute[fin] - 1).max()
        print(f"closed form vs brute force on {len(genes)} genes: max relative difference {rel:.2e}")
        assert rel < 1e-6

    stat = effect / se
    extra = {}
    if cluster is None:
        p = 2 * norm.sf(np.abs(stat))
        z = stat
    else:  # few clusters per TF: t reference with (clusters - 1) df, z = the normal quantile of the same p
        df = np.maximum(n_cl - 1, 1)[None, :]
        p = 2 * student_t.sf(np.abs(stat), df)
        z = np.sign(stat) * norm.isf(np.maximum(p, 1e-300) / 2)
        extra = {"t": stat.astype(np.float32), "se_model": se_model.astype(np.float32),
                 "n_clusters": n_cl, "cluster_key": args.cluster_key}
        ratio = se / se_model
        fin = np.isfinite(ratio)
        print(f"clusters per TF: median {np.median(n_cl):.0f}, min {n_cl.min()}; "
              f"cluster-robust / model SE: median {np.median(ratio[fin]):.2f}, "
              f"IQR [{np.percentile(ratio[fin], 25):.2f}, {np.percentile(ratio[fin], 75):.2f}]")
    p[~np.isfinite(se)] = np.nan
    padj = bh_by_column(p)
    n_sig = int(np.nansum(padj < 0.05))
    print(f"{int(np.isfinite(p).sum()):,} tested pairs, {n_sig:,} with padj < 0.05")
    torch.save({
        # float32 keeps the file small enough for Git; the effect is state_dict['W'] of the source checkpoint
        "se": se.astype(np.float32), "z": z.astype(np.float32), "padj": padj.astype(np.float32),
        "gene_names": ckpt["gene_names"], "regulator_names": ckpt["regulator_names"],
        "source": str(args.checkpoint), **extra,
    }, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
