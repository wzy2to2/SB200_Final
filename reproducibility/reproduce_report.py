"""Redraw Figures 1, 2 and 5 of the report and print Tables 1 and 2 and the other numbers quoted in Sections 4.1,
4.4 and 5, from fitted models committed in this repository.

Run from the repository root:
    python reproducibility/reproduce_report.py

Writes reproducibility/Fig1.png, Fig2.png and Fig5.png and prints both tables. Figures 3 and 4 are drawn by
reproducibility/Fig3.ipynb and Fig4.ipynb.

No raw data are needed. The inputs are:
- results/grn_tf_only_total.pt and _wald.pt          TF-only model and its Wald z-scores
- results/sigma_programs_total.pt                     sigma-factor mixtures W and programs P (step 1 of the sigma model)
- results/grn_tf_on_sigma_total_wald.pt               Wald z-scores of the sigma-factor model (step 2)
- results/grn_tf_only_total_gprior{,_m0.05}_wald.pt   TF-only model with the signed prior (m = 0 and m = 0.05)
- results/grn_tf_on_global_total_rank3{,_loo}_wald.pt TF-only model refitted on rank-3 shared programs (Section 5)
- results/deseq2.csv                                  DESeq2 baseline
- results/control_mean_total.csv                      each gene's mean normalized count in the control lineages
- data/tf_network.csv, data/tf_list.txt               RegulonDB reference and the 186 TFs

results/control_mean_total.csv is the only input computed from the raw counts. With the AnnData file in
data/adata_filt.h5ad, `--write-control-means` recomputes it before drawing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import plotting  # noqa: E402
from evaluate import auprc, candidate_masks, scale_per_regulator  # noqa: E402
from g_prior import signed_network, split_signed_edges  # noqa: E402
from regulondb import edge_matrix  # noqa: E402

OUT = ROOT / "reproducibility"
RES = ROOT / "results"
CONTROL_MEANS = RES / "control_mean_total.csv"


def write_control_means():
    """Mean normalized count (reads / total-count size factor) of each gene over the 782 control lineages."""
    import anndata as ad
    from data import GRNData

    adata = ad.read_h5ad(ROOT / "data" / "adata_filt.h5ad")
    regs = (ROOT / "data" / "tf_list.txt").read_text().split()
    data = GRNData.from_anndata(adata, regs, size_factor="total")
    ctrl = data.is_control.numpy()
    norm = data.counts.numpy()[ctrl] / np.exp(data.log_s.numpy()[ctrl])[:, None]
    pd.DataFrame({"gene": adata.var_names.astype(str), "mean_normalized_count": norm.mean(0)}).to_csv(
        CONTROL_MEANS, index=False)
    print(f"wrote {CONTROL_MEANS.relative_to(ROOT)} ({int(ctrl.sum())} control lineages)")


def load():
    """The inputs of Figures 1 and 2, aligned to genes x TFs, without reading the raw data."""
    tf = torch.load(RES / "grn_tf_only_total.pt", weights_only=False, map_location="cpu")
    genes = pd.Index(tf["gene_names"])
    regs = (ROOT / "data" / "tf_list.txt").read_text().split()

    def aligned(path, key=None):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        m = ck["state_dict"]["W"] if key is None else ck[key]
        m = m.numpy() if torch.is_tensor(m) else np.asarray(m)
        return pd.DataFrame(m, index=ck["gene_names"], columns=ck["regulator_names"]).loc[genes, regs].to_numpy()

    gt = edge_matrix(pd.read_csv(ROOT / "data" / "tf_network.csv"), genes, regs)
    allowed = np.ones(gt.shape, bool)                       # every pair except a TF with its own gene
    gi = {g: i for i, g in enumerate(genes)}
    for j, r in enumerate(regs):
        if r in gi:
            allowed[gi[r], j] = False
    ri = {r: j for j, r in enumerate(regs)}
    deseq = np.zeros(gt.shape)                              # -log2 FC on DESeq2's significant pairs, 0 elsewhere
    for t, g, l2fc in pd.read_csv(RES / "deseq2.csv")[["TF", "target", "log2FC"]].itertuples(index=False):
        if t in ri and g in gi:
            deseq[gi[g], ri[t]] = -l2fc
    means = pd.read_csv(CONTROL_MEANS, index_col="gene")["mean_normalized_count"]
    return dict(genes=genes, regs=regs, gt=gt, allowed=allowed, deseq=deseq,
                effect=aligned(RES / "grn_tf_only_total.pt"),                 # a_j G_jg (natural log, + = activation)
                z=np.nan_to_num(aligned(RES / "grn_tf_only_total_wald.pt", "z")),
                sigma_k_z=np.nan_to_num(aligned(RES / "grn_tf_on_sigma_total_wald.pt", "z")),
                ctrl_mean=means.loc[genes].to_numpy())


def table1(d):
    """AUPRC over all reference edges and over the 680 held-out edges, and known edges among the top 500 pairs."""
    signs = signed_network(ROOT / "data" / "tf_network.csv", list(d["genes"]), d["regs"])
    test = split_signed_edges(signs, 42)[2].T.numpy()      # held-out edges of the per-TF split (seed 42)
    masks = candidate_masks(d["gt"], list(d["genes"]), d["regs"], heldout=test)
    gt_held = np.where(test, d["gt"], np.nan)
    known = np.isfinite(d["gt"])[d["allowed"]]
    rows = [("Random", None), ("TF-only model, by effect size", d["effect"]), ("DESeq2", d["deseq"]),
            ("TF-only model, by Wald z", d["z"]), ("Sigma-factor model, by Wald z", d["sigma_k_z"])]
    out = []
    for name, score in rows:
        if score is None:
            n_all, n_held = masks["full"].sum(), masks["holdout"].sum()
            out.append((name, known.mean(), np.isfinite(gt_held)[masks["holdout"]].sum() / n_held,
                        500 * known.mean()))
            continue
        top = np.argsort(-np.abs(score[d["allowed"]]), kind="stable")[:500]
        out.append((name, auprc(score, masks["full"], d["gt"])[0], auprc(score, masks["holdout"], gt_held)[0],
                    known[top].sum()))
    return pd.DataFrame(out, columns=["Ranking", "AUPRC, all edges", "AUPRC, held-out edges",
                                      "Known edges in top 500"]).set_index("Ranking")


def table2(d):
    """AUPRC of the Wald z-scores on the validation edges, the held-out edges and all edges, with and without the
    signed prior. The prior sees only the 2,025 prior edges of the per-TF split; the 682 validation and 680
    held-out edges are each scored against pairs without any RegulonDB annotation."""
    genes, regs = list(d["genes"]), d["regs"]
    signs = signed_network(ROOT / "data" / "tf_network.csv", genes, regs)
    _, validation, test = (m.T.numpy() for m in split_signed_edges(signs, 42))
    scopes = {"Validation": (candidate_masks(d["gt"], genes, regs, heldout=validation)["holdout"],
                             np.where(validation, d["gt"], np.nan)),
              "Held-out": (candidate_masks(d["gt"], genes, regs, heldout=test)["holdout"], np.where(test, d["gt"], np.nan)),
              "All edges": (d["allowed"], d["gt"])}
    models = [("TF-only (no prior)", "grn_tf_only_total_wald.pt"),
              ("Selected prior (m = 0, f = 1e-2)", "grn_tf_only_total_gprior_wald.pt"),
              ("Strong prior (m = 0.05, f = 1e-2)", "grn_tf_only_total_gprior_m0.05_wald.pt")]
    rows = []
    for name, path in models:
        ck = torch.load(RES / path, weights_only=False, map_location="cpu")
        z = pd.DataFrame(np.asarray(ck["z"]), index=ck["gene_names"], columns=ck["regulator_names"])
        z = np.nan_to_num(z.loc[d["genes"], regs].to_numpy())
        rows.append([name] + [auprc(z, mask, ref)[0] for mask, ref in scopes.values()])
    return pd.DataFrame(rows, columns=["Model"] + list(scopes)).set_index("Model")


def target_response(d, low_expression=0.1):
    """How many RegulonDB interactions show a response of the target when the TF is knocked down (|z| of the TF-only
    model), overall and for TFs that are barely expressed in the control clones (Section 5)."""
    known = np.isfinite(d["gt"]) & d["allowed"]
    az = np.abs(d["z"])
    means = pd.read_csv(CONTROL_MEANS, index_col="gene")["mean_normalized_count"]
    low = np.array([means[r] for r in d["regs"]]) < low_expression
    k_low, k_rest = known[:, low], known[:, ~low]
    return {"interactions": int(known.sum()), "abs_z_below_2": int((az[known] < 2).sum()),
            "low_tfs": int(low.sum()), "low_interactions": int(k_low.sum()),
            "low_frac_detected": float((az[:, low][k_low] >= 2).mean()),
            "other_frac_detected": float((az[:, ~low][k_rest] >= 2).mean())}

def global_programs(d):
    """AUPRC over all RegulonDB interactions for the alternatives to sigma factor programs discussed in Section 5:
    a rank-3 program shared across knockdowns (src/global_program.py), estimated from all knockdowns or without the
    knockdown of the TF being scored, and the TF-only z-statistics divided by their norm within each TF."""
    def z_of(name):
        ck = torch.load(RES / name, weights_only=False, map_location="cpu")
        z = pd.DataFrame(np.asarray(ck["z"]), index=ck["gene_names"], columns=ck["regulator_names"])
        return np.nan_to_num(z.loc[d["genes"], d["regs"]].to_numpy())
    rows = [("TF-only", d["z"]),
            ("Rank-3 shared programs, from all knockdowns", z_of("grn_tf_on_global_total_rank3_wald.pt")),
            ("Rank-3 shared programs, without the scored TF", z_of("grn_tf_on_global_total_rank3_loo_wald.pt")),
            ("TF-only, z divided by its norm within each TF", scale_per_regulator(d["z"], d["allowed"]))]
    broad = [d["regs"].index(t) for t in ("racr", "iscr", "metj", "pdhr", "fis")]
    tf_of_pair = np.nonzero(d["allowed"])[1]

    def broad_in_top(z, k=1000):
        top = np.argsort(-np.abs(z[d["allowed"]]), kind="stable")[:k]
        return int(np.isin(tf_of_pair[top], broad).sum())
    return pd.DataFrame([(name, auprc(z, d["allowed"], d["gt"])[0], broad_in_top(z)) for name, z in rows],
                        columns=["Ranking by Wald z", "AUPRC, all", "Top 1,000 from the five broad TFs"]
                        ).set_index("Ranking by Wald z")


def deseq2_agreement(d):
    """Pearson correlation between the TF-only model's log fold changes and DESeq2's, over the pairs DESeq2 reports
    as significant (Section 4.1), and the share of those pairs with the same sign."""
    m = d["deseq"] != 0                                     # DESeq2's significant pairs; both scores are -log FC
    r = np.corrcoef(d["effect"][m], d["deseq"][m])[0, 1]
    return int(m.sum()), float(r), float(np.mean(np.sign(d["effect"][m]) == np.sign(d["deseq"][m])))


def truncated_auprc(d, n_pairs=9230):
    """AUPRC of the TF-only Wald ranking when, like DESeq2's list, only its n_pairs top-ranked pairs keep a score
    and all others score zero (Section 4.1)."""
    z = np.abs(d["z"])
    threshold = np.sort(z[d["allowed"]])[::-1][n_pairs - 1]
    return auprc(np.where(z >= threshold, z, 0.0), d["allowed"], d["gt"])[0]


def sigma_changes(d):
    """How adding the sigma factor programs changes the Wald z-statistics (Section 4.4): median change of |z| among
    pairs with |z| > 3 in the TF-only model, the five broad-response TFs' pairs among the 1,000 top-ranked, and,
    for each of these TFs, the fraction of its summed squared z-statistics that the sigma factor component removes,
    1 - sum_g z_sigma^2 / sum_g z_TF-only^2."""
    known = np.isfinite(d["gt"]) & d["allowed"]
    z0, z1 = d["z"], d["sigma_k_z"]
    resp = d["allowed"] & (np.abs(z0) > 3)
    ratio = np.abs(z1) / np.maximum(np.abs(z0), 1e-12)
    broad = ["racr", "iscr", "metj", "pdhr", "fis"]
    cols = [d["regs"].index(t) for t in broad]
    tf_of_pair = np.nonzero(d["allowed"])[1]

    def broad_in_top(z, k=1000):
        top = np.argsort(-np.abs(z[d["allowed"]]), kind="stable")[:k]
        return int(np.isin(tf_of_pair[top], cols).sum())
    removed = {t: 1 - np.sum(z1[d["allowed"][:, j], j] ** 2) / np.sum(z0[d["allowed"][:, j], j] ** 2)
               for t, j in zip(broad, cols)}
    return {"median |z| change, annotated": float(np.median(ratio[resp & known]) - 1),
            "median |z| change, unannotated": float(np.median(ratio[resp & ~known]) - 1),
            "broad TFs in top 1,000, TF-only": broad_in_top(z0), "broad TFs in top 1,000, sigma": broad_in_top(z1),
            "squared z removed": removed}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write-control-means", action="store_true",
                        help="recompute results/control_mean_total.csv from data/adata_filt.h5ad first")
    args = parser.parse_args()
    if args.write_control_means:
        write_control_means()

    d = load()
    stats = plotting.target_expression(d, OUT / "Fig1.png")
    stats.update(plotting.known_among_top(d, OUT / "Fig2.png"))
    stats.update(plotting.absorbed_by_program(plotting.load_sigma(), OUT / "Fig5.png"))
    print("wrote reproducibility/Fig1.png, Fig2.png, Fig5.png")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    pd.set_option("display.width", 160)
    n, r, same = deseq2_agreement(d)
    print(f"\nSection 4.1: log fold changes of the TF-only model vs DESeq2 over its {n:,} significant pairs: "
          f"Pearson r = {r:.3f}, same sign for {same:.1%}")
    print(f"Section 4.1: AUPRC of the Wald ranking truncated to its 9,230 top-ranked pairs: {truncated_auprc(d):.4f}")
    print("\nTable 1")
    print(table1(d).round({"AUPRC, all edges": 4, "AUPRC, held-out edges": 4, "Known edges in top 500": 1}).to_string())
    c = sigma_changes(d)
    print(f"\nSection 4.4: median |z| change among pairs with |z| > 3: annotated {c['median |z| change, annotated']:+.1%}, "
          f"unannotated {c['median |z| change, unannotated']:+.1%}; pairs of the five broad-response TFs among the "
          f"1,000 top-ranked: {c['broad TFs in top 1,000, TF-only']} (TF-only), {c['broad TFs in top 1,000, sigma']} (sigma)")
    print("  fraction of summed squared z removed by the sigma factor component: "
          + ", ".join(f"{plotting.pretty(t)} {v:.1%}" for t, v in c["squared z removed"].items()))
    print("\nTable 2")
    print(table2(d).round(4).to_string())
    r = target_response(d)
    print(f"\nSection 5: {r['abs_z_below_2']:,} of {r['interactions']:,} RegulonDB interactions have |z| < 2; the "
          f"{r['low_tfs']} TFs with fewer than 0.1 reads per control clone account for {r['low_interactions']} interactions, "
          f"{r['low_frac_detected']:.1%} of them with |z| >= 2 (other TFs: {r['other_frac_detected']:.1%})")
    print("\nSection 5: shared programs and rescaling")
    print(global_programs(d).round(4).to_string())


if __name__ == "__main__":
    main()
