"""Slide figures for the current model state. Run from the repo root:
    python docs/figures/make_figures.py
Writes docs/figures/fig{1,2,3,4,6,7,8,9}_*.png (16:9; fig5 comes from make_schematic.py)
and prints the numbers quoted in docs/figures/captions.md. fig7 needs
results/holdout/heldout_gain_guide.csv from src/heldout.py and is skipped without it.
"""

import sys
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from data import GRNData  # noqa: E402
from evaluate import auprc, per_regulator_ap  # noqa: E402
from regulondb import edge_matrix  # noqa: E402

OUT = ROOT / "docs" / "figures"
SIZE = (8, 4.5)  # inches, 16:9
INK, INK2, MUTED, GRID, FILL = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#d9d8d3"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "center",
    "axes.titlepad": 12, "axes.labelsize": 15, "axes.labelpad": 6, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 13, "legend.frameon": False, "legend.handlelength": 1.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.linewidth": 1.0,
    "figure.facecolor": "white", "axes.facecolor": "white", "text.color": INK,
    "lines.linewidth": 2.5, "savefig.dpi": 300,
})


def new_figure():
    fig, ax = plt.subplots(figsize=SIZE, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.2)
    return fig, ax


def load():
    adata = ad.read_h5ad(ROOT / "data" / "adata_filt.h5ad")
    genes = pd.Index(adata.var_names.astype(str))
    regs = (ROOT / "data" / "tf_list.txt").read_text().split()
    gt = edge_matrix(pd.read_csv(ROOT / "data" / "tf_network.csv"), genes, regs)
    gi = {g: i for i, g in enumerate(genes)}
    ri = {r: i for i, r in enumerate(regs)}
    allowed = np.ones(gt.shape, bool)
    for j, r in enumerate(regs):
        if r in gi:
            allowed[gi[r], j] = False
    deseq = np.zeros(gt.shape)  # -log2FC on DESeq2's significant pairs, 0 elsewhere (as in comparison.ipynb)
    for tf, t, l2fc in pd.read_csv(ROOT / "results" / "deseq2.csv")[["TF", "target", "log2FC"]].itertuples(index=False):
        if tf in ri and t in gi:
            deseq[gi[t], ri[tf]] = -l2fc

    def aligned(m, ckpt):
        return pd.DataFrame(m, index=ckpt["gene_names"], columns=ckpt["regulator_names"]).loc[genes, regs].to_numpy()

    tf = torch.load(ROOT / "results" / "grn_tf_only.pt", weights_only=False)
    wald = torch.load(ROOT / "results" / "grn_tf_only_wald.pt", weights_only=False)
    sigma = torch.load(ROOT / "results" / "grn_sigma.pt", weights_only=False)
    data = GRNData.from_anndata(adata, regs)
    ctrl = data.is_control.numpy()
    norm = data.counts.numpy()[ctrl] / np.exp(data.log_s.numpy()[ctrl])[:, None]
    return dict(
        gt=gt, allowed=allowed, deseq=deseq,
        effect=aligned(tf["state_dict"]["W"].numpy(), tf),            # a_j G_jg, natural log, + = activation
        z=np.nan_to_num(aligned(wald["z"], wald), nan=0.0),
        significant=(np.nan_to_num(aligned(wald["padj"], wald), nan=1.0) < 0.05) & allowed, regs=regs,
        W=sigma["params"]["W"].numpy(), sigma_names=sigma["sigma_names"],
        log_s=data.log_s.numpy(), strain=data.strain.numpy(), strain_names=data.strain_names,
        ctrl_mean=norm.mean(0), n_ctrl=int(ctrl.sum()),
    )


def fig1_effects_vs_deseq2(d):
    m = (d["deseq"] != 0) & d["allowed"]
    x = -d["deseq"][m]                     # DESeq2 log2FC, knockdown vs control
    y = -d["effect"][m] / np.log(2)        # TF-only model log2FC, knockdown vs control
    r = np.corrcoef(x, y)[0, 1]
    agree = np.mean(np.sign(x) == np.sign(y))
    fig, ax = new_figure()
    lo, hi = -4, 6
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.scatter(x, y, s=6, color=INK2, alpha=0.3, lw=0, zorder=2, rasterized=True)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="DESeq2 log$_2$ fold change",
           ylabel="TF-only log$_2$ fold change", title="Knockdown fold changes: TF-only model vs DESeq2")
    ax.text(0.04, 0.96, f"r = {r:.3f}\nn = {m.sum():,} pairs", transform=ax.transAxes, va="top", color=INK2)
    fig.savefig(OUT / "fig1_effects_vs_deseq2.png")
    plt.close(fig)
    return {"fig1 pairs": int(m.sum()), "fig1 r": round(r, 3), "fig1 same sign": round(agree, 3)}


def fig2_edge_recovery(d):
    allowed, gt = d["allowed"], d["gt"]
    n_pairs, n_edges = int(allowed.sum()), int(np.isfinite(gt[allowed]).sum())
    prevalence = n_edges / n_pairs
    fig, ax = new_figure()
    stats = {"fig2 candidate pairs": n_pairs, "fig2 RegulonDB edges": n_edges, "fig2 random AUPRC": round(prevalence, 4)}
    for label, w, color in [("DESeq2", d["deseq"], AQUA),
                            ("TF-only, |Wald z|", d["z"], BLUE),
                            ("TF-only, |log FC|", d["effect"], ORANGE)]:
        ap, c = auprc(w, allowed, gt)
        keep = c["recall"] <= 0.3
        if label == "DESeq2":  # drop the flat tail where DESeq2's unscored pairs are tied at 0
            keep &= c["precision"] > 2 * prevalence
        ax.plot(c["recall"][keep], c["precision"][keep], color=color, label=f"{label}  ({ap:.3f})")
        stats[f"fig2 AUPRC {label}"] = round(ap, 4)
    ax.axhline(prevalence, color=MUTED, lw=1.2, ls="--", label=f"Random  ({prevalence:.3f})")
    ax.set(xlim=(0, 0.3), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title="Recovery of RegulonDB edges")
    ax.legend(loc="upper right", title="Ranking method (AUPRC)", title_fontsize=13, alignment="left")
    fig.savefig(OUT / "fig2_edge_recovery.png")
    plt.close(fig)
    return stats


def fig6_cumulative_hits(d, k_max=500):
    allowed, gt = d["allowed"], d["gt"]
    hit = np.isfinite(gt[allowed])
    prevalence = hit.mean()
    ks = np.arange(1, k_max + 1)
    fig, ax = new_figure()
    stats = {}
    for label, w, color in [("DESeq2", d["deseq"], AQUA),
                            ("TF-only, |Wald z|", d["z"], BLUE),
                            ("TF-only, |log FC|", d["effect"], ORANGE)]:
        order = np.argsort(-np.abs(w[allowed]), kind="stable")[:k_max]
        cum = np.cumsum(hit[order])
        ax.step(np.r_[0, ks], np.r_[0, cum], where="post", color=color, label=label)
        stats[f"fig6 hits in top {k_max}, {label}"] = int(cum[-1])
    ax.plot([0, k_max], [0, k_max * prevalence], color=MUTED, lw=1.2, ls="--", label="Random (expected)")
    stats[f"fig6 hits in top {k_max}, random expected"] = round(k_max * prevalence, 1)
    ax.set(xlim=(0, k_max), ylim=(0, None), xlabel="Top K TF–gene pairs (ranked by score)",
           ylabel="Cumulative RegulonDB edges", title="RegulonDB edges among top-ranked TF–gene pairs")
    ax.legend(loc="upper left", title="Ranking method", title_fontsize=13, alignment="left")
    fig.savefig(OUT / "fig6_cumulative_hits.png")
    plt.close(fig)
    return stats


def fig3_target_expression(d):
    allowed = d["allowed"]
    gene_of = np.broadcast_to(np.arange(allowed.shape[0])[:, None], allowed.shape)[allowed]
    logmean = np.log10(np.clip(d["ctrl_mean"], 1e-3, None))
    bins = np.linspace(-3, 3, 37)
    fig, ax = new_figure()
    ax.hist(logmean, bins=bins, density=True, color=FILL, label="All genes")
    stats = {"fig3 genes": len(logmean), "fig3 median all genes": float(f"{10 ** np.median(logmean):.2g}")}
    for label, w, color in [("Top 5,000, |log FC|", d["effect"], ORANGE), ("Top 5,000, |Wald z|", d["z"], BLUE)]:
        v = logmean[gene_of[np.argsort(-np.abs(w[allowed]), kind="stable")[:5000]]]
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2.5, color=color, label=label)
        stats[f"fig3 median {label}"] = float(f"{10 ** np.median(v):.2g}")
    ax.set(xlim=(-3, 3), xlabel="Mean expression in controls (log$_{10}$ normalized counts)", ylabel="Density",
           title="Expression of target genes in top-ranked TF–gene pairs")
    ax.set_xticks(range(-3, 4))
    ax.legend(loc="upper right")
    fig.savefig(OUT / "fig3_target_expression.png")
    plt.close(fig)
    return stats


def fig4_fecI_weight(d):
    w = d["W"][:, d["sigma_names"].index("feci")]
    x = d["log_s"] / np.log(2)
    fig, ax = new_figure()
    stats = {"fig4 median FecI weight": round(float(np.median(w)), 2),
             "fig4 r(log(1-W), log s), all cells": round(float(np.corrcoef(np.log(1 - w), d["log_s"])[0, 1]), 2)}
    for b, (name, color) in enumerate(zip(d["strain_names"], [INK2, VIOLET])):
        m = d["strain"] == b
        r = np.corrcoef(x[m], w[m])[0, 1]
        ax.scatter(x[m], w[m], s=6, color=color, alpha=0.3, lw=0, rasterized=True,
                   label=f"{name.upper()}  (r = {r:.2f})".replace("-", "\u2212"))
        stats[f"fig4 {name} cells"] = int(m.sum())
        stats[f"fig4 {name} r(W, log s)"] = round(float(r), 2)
        stats[f"fig4 {name} median W"] = round(float(np.median(w[m])), 2)
    ax.set(ylim=(0, 1), xlabel="Size factor (log$_2$)", ylabel="FecI weight",
           title="FecI weight vs size factor (sigma + TF model)")
    leg = ax.legend(loc="lower left", markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.savefig(OUT / "fig4_fecI_weight.png")
    plt.close(fig)
    return stats


def fig7_heldout_gain(d, path=ROOT / "results" / "holdout" / "heldout_gain_guide.csv"):
    if not path.exists():
        print(f"fig7 skipped: {path} not found")
        return {}
    t = pd.read_csv(path).sort_values("gain_shrunk").reset_index(drop=True)
    x = np.arange(len(t))
    fig, ax = new_figure()
    ax.axhline(0, color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.scatter(x, t["gain_raw"], s=14, color=ORANGE, lw=0, alpha=0.8, label="Raw effects", zorder=2)
    ax.scatter(x, t["gain_shrunk"], s=14, color=BLUE, lw=0, label="Shrunk effects", zorder=3)
    ax.set_yscale("symlog", linthresh=10)
    ax.set(xlim=(-2, len(t) + 1), xlabel="TFs, ordered by gain with shrunk effects",
           ylabel="Gain over no-effect model\n(nats per held-out colony)", title="Predicting knockdown colonies on new guides")
    ax.set_xticks([])
    ax.legend(loc="upper left", markerscale=1.6)
    fig.savefig(OUT / "fig7_heldout_gain.png")
    plt.close(fig)
    return {"fig7 TFs": len(t), "fig7 better than null, raw": int((t["gain_raw"] > 0).sum()),
            "fig7 better than null, shrunk": int((t["gain_shrunk"] > 0).sum()),
            "fig7 median gain raw": round(float(t["gain_raw"].median()), 1),
            "fig7 median gain shrunk": round(float(t["gain_shrunk"].median()), 1)}


def fig8_edge_fate(d):
    allowed, known = d["allowed"], np.isfinite(d["gt"]) & d["allowed"]
    n_sig = d["significant"].sum(axis=0)
    g, j = np.nonzero(known)
    fate = np.where(n_sig[j] < 5, 0, np.where(d["ctrl_mean"][g] < 0.1, 1, np.where(d["significant"][g, j], 3, 2)))
    labels = ["TF knockdown changes\nalmost nothing", "Target barely\nexpressed", "Missed (TF responds,\ntarget expressed)",
              "Recovered\n(adjusted p < 0.05)"]
    counts = np.bincount(fate, minlength=4)
    fig, ax = new_figure()
    y = np.arange(4)[::-1]
    ax.barh(y, counts, color=[MUTED, FILL, ORANGE, BLUE], height=0.62)
    for yi, c in zip(y, counts):
        ax.text(c + 25, yi, f"{c:,}  ({c / counts.sum():.0%})", va="center", color=INK2, fontsize=13)
    ax.set_yticks(y, labels)
    ax.set(xlim=(0, counts.max() * 1.3), xlabel="RegulonDB edges", title=f"Where the {counts.sum():,} RegulonDB edges end up")
    ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig8_edge_fate.png")
    plt.close(fig)
    return {f"fig8 {lab.replace(chr(10), ' ')}": int(c) for lab, c in zip(labels, counts)} | {
        "fig8 TFs with < 5 significant targets": int((n_sig < 5).sum())}


def fig9_per_tf_ap(d):
    ours = per_regulator_ap(d["z"], d["allowed"], d["gt"], d["regs"], min_known=5)
    theirs = per_regulator_ap(d["deseq"], d["allowed"], d["gt"], d["regs"], min_known=5)
    responsive = d["significant"].sum(axis=0)[[d["regs"].index(r) for r in ours.index]] >= 5
    fig, ax = new_figure()
    lo = 2e-3
    ax.plot([lo, 1], [lo, 1], color=MUTED, lw=1.2, ls="--", zorder=1)
    for sel, color, label in [(~responsive, MUTED, "TF changes < 5 genes"), (responsive, BLUE, "TF changes ≥ 5 genes")]:
        ax.scatter(ours.ap[sel].clip(lower=lo), theirs.ap[sel].clip(lower=lo), s=22, color=color, alpha=0.8, lw=0,
                   label=label, zorder=2)
    better = int((ours.ap > theirs.ap).sum())
    ax.set(xscale="log", yscale="log", xlim=(lo, 1), ylim=(lo, 1), xlabel="Per-TF AP, TF-only Wald z",
           ylabel="Per-TF AP, DESeq2", title="Recovering each TF’s known targets")
    ax.legend(loc="upper left", title=f"Wald z higher for {better} of {len(ours)} TFs", title_fontsize=13, alignment="left")
    fig.savefig(OUT / "fig9_per_tf_ap.png")
    plt.close(fig)
    return {"fig9 TFs": len(ours), "fig9 Wald z higher": better, "fig9 DESeq2 higher": int((ours.ap < theirs.ap).sum())}


def main():
    d = load()
    stats = {"control cells": d["n_ctrl"]}
    for fn in (fig1_effects_vs_deseq2, fig2_edge_recovery, fig3_target_expression, fig4_fecI_weight,
               fig6_cumulative_hits, fig7_heldout_gain, fig8_edge_fate, fig9_per_tf_ap):
        stats.update(fn(d))
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
