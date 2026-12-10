"""Plotting code for report Figures 1, 2 and 5, used by reproduce_report.py.

Figure 1: expression in the control clones of the target genes of the top-ranked pairs under each ranking.
Figure 2: annotated interactions among the K top-ranked pairs, for each ranking.
Figure 5: the part of each responding gene's knockdown response that the sigma factor component absorbs.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from regulondb import edge_matrix  # noqa: E402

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


# ---------- Figure 1 ----------

def target_expression(d, path):
    """Histogram of log10 mean control expression for all genes and for the target genes of the 5,000 top-ranked
    pairs under |effect|, |Wald z| and DESeq2. Means below 0.001 are placed in the leftmost bin."""
    allowed = d["allowed"]
    gene_of = np.broadcast_to(np.arange(allowed.shape[0])[:, None], allowed.shape)[allowed]
    logmean = np.log10(np.clip(np.asarray(d["ctrl_mean"], dtype=np.float64), 1e-3, None))  # float32 would put clipped genes below -3
    bins = np.linspace(-3, 3, 37)
    fig, ax = new_figure()
    ax.hist(logmean, bins=bins, density=True, color=FILL, label="All genes")
    stats = {"Fig1 median, all genes": float(f"{10 ** np.median(logmean):.2g}")}
    rankings = [("Top 5,000, |log FC|", d["effect"], ORANGE), ("Top 5,000, |Wald z|", d["z"], BLUE),
                ("Top 5,000, DESeq2", d["deseq"], AQUA)]
    for label, w, color in rankings:
        v = logmean[gene_of[np.argsort(-np.abs(w[allowed]), kind="stable")[:5000]]]
        ax.hist(v, bins=bins, density=True, histtype="step", lw=2.5, color=color, label=label)
        stats[f"Fig1 median, {label}"] = float(f"{10 ** np.median(v):.2g}")
    ax.set(xlim=(-3, 3), xlabel="Mean expression in controls (log$_{10}$ normalized counts)", ylabel="Density",
           title="Expression of target genes in top-ranked TF–gene pairs")
    ax.set_xticks(range(-3, 4))
    ax.legend(loc="upper right")
    fig.savefig(path)
    plt.close(fig)
    return stats


# ---------- Figure 2 ----------

def known_among_top(d, path, k_max=500):
    """Cumulative number of annotated interactions among the K top-ranked pairs, K = 1..k_max, for DESeq2, the
    TF-only model by |Wald z| and by |effect|, and the sigma factor model by |Wald z|."""
    allowed, gt = d["allowed"], d["gt"]
    hit = np.isfinite(gt[allowed])
    prevalence = hit.mean()
    ks = np.arange(1, k_max + 1)
    fig, ax = new_figure()
    stats = {}
    rankings = [("DESeq2", d["deseq"], AQUA), ("TF-only, |Wald z|", d["z"], BLUE),
                ("TF-only, |log FC|", d["effect"], ORANGE), ("Sigma per knockdown, |Wald z|", d["sigma_k_z"], VIOLET)]
    for label, w, color in rankings:
        order = np.argsort(-np.abs(w[allowed]), kind="stable")[:k_max]
        cum = np.cumsum(hit[order])
        ax.step(np.r_[0, ks], np.r_[0, cum], where="post", color=color, label=label)
        stats[f"Fig2 annotated in top {k_max}, {label}"] = int(cum[-1])
    ax.plot([0, k_max], [0, k_max * prevalence], color=MUTED, lw=1.2, ls="--", label="Random (expected)")
    stats[f"Fig2 annotated in top {k_max}, random expected"] = round(k_max * prevalence, 1)
    ax.set(xlim=(0, k_max), ylim=(0, None), xlabel="Top K TF–gene pairs (ranked by score)",
           ylabel="Cumulative RegulonDB edges", title="RegulonDB edges among top-ranked TF–gene pairs")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.09))  # the upper left is crowded by the curves
    fig.savefig(path)
    plt.close(fig)
    return stats


# ---------- Figure 5 ----------

SIGMA_ORDER = ["rpod", "rpos", "rpoh", "rpoe", "rpon", "flia", "feci"]
# Program that carries most of a gene's baseline, used to color Figure 5.
PROGRAM_GROUPS = [("σ70", BLUE), ("σ54", ORANGE), ("σ19", VIOLET), ("Other alternative σ", AQUA),
                  ("no dominant program", "#b9b8b3")]


def pretty(name):
    """Protein name of a TF from its gene name, e.g. racr -> RacR."""
    return name[0].upper() + name[1:-1] + name[-1].upper() if len(name) == 4 else name.capitalize()


def load_sigma():
    """Sigma factor mixtures W (row 0: controls, row j + 1: knockdown of TF j) and programs P, with the TF-only
    effects, standard errors and z-statistics they are compared with."""
    sk = torch.load(RES / "sigma_programs_total.pt", weights_only=False, map_location="cpu")
    genes = list(sk["gene_names"])
    regs = list(sk["regulator_names"])
    order = [sk["sigma_names"].index(s) for s in SIGMA_ORDER]
    P = sk["params"]["P"].numpy().astype(float)[order]            # P_scale is per gene, so it cancels in shares
    W = sk["params"]["W"].numpy().astype(float)[:, order]

    def frame(path, key):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        return pd.DataFrame(np.asarray(ck[key], dtype=float), index=ck["gene_names"],
                            columns=ck["regulator_names"]).loc[genes]

    tf_ck = torch.load(RES / "grn_tf_only_total.pt", weights_only=False, map_location="cpu")
    effect = pd.DataFrame(tf_ck["state_dict"]["W"].numpy().astype(float), index=tf_ck["gene_names"],
                          columns=tf_ck["regulator_names"]).loc[genes, regs].to_numpy()
    se = frame(RES / "grn_tf_only_total_wald.pt", "se")[regs].to_numpy()
    z0 = np.nan_to_num(frame(RES / "grn_tf_only_total_wald.pt", "z")[regs].to_numpy())
    gt = edge_matrix(pd.read_csv(ROOT / "data" / "tf_network.csv"), pd.Index(genes), regs)
    allowed = np.ones(gt.shape, bool)
    gi = {g: i for i, g in enumerate(genes)}
    for j, r in enumerate(regs):
        if r in gi:
            allowed[gi[r], j] = False
    return dict(regs=regs, P=P, W=W, effect=effect, se=se, z0=z0, known=np.isfinite(gt) & allowed, allowed=allowed)


def program_group(d):
    """Group each gene by the program that carries most of its baseline under the control mixture (share > 0.5)."""
    share = d["W"][0][:, None] * d["P"] / (d["W"][0] @ d["P"])
    names = np.array(["σ70", "Other alternative σ", "Other alternative σ", "Other alternative σ", "σ54",
                      "Other alternative σ", "σ19"])
    return np.where(share.max(0) > 0.5, names[share.argmax(0)], "no dominant program")


def absorbed_by_program(d, path, tfs=("racr", "iscr")):
    """For each responding gene (|z| > 3 in the TF-only model) of each knockdown: x, its TF-only log2 fold change;
    y, the log2 change the sigma factor component contributes to the same knockdown relative to the controls,
    log2(W_r P_g / W_0 P_g). On y = 0 nothing is absorbed; on y = x everything is."""
    W, P = d["W"], d["P"]
    absorbed = np.log2((W[1:] @ P) / (W[0] @ P)).T          # genes x TFs (row j + 1 of W is knockdown j)
    lfc = -d["effect"] / np.log(2)                           # TF-only log2 fold change
    ok = d["allowed"] & np.isfinite(d["se"])
    group = program_group(d)
    fig, axes = plt.subplots(1, len(tfs), figsize=(4.4 * len(tfs), 6.0), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.15, h_pad=0.2)
    out = {}
    for ax, tf in zip(np.atleast_1d(axes), tfs):
        j = d["regs"].index(tf)
        resp = ok[:, j] & (np.abs(d["z0"][:, j]) > 3)
        known = resp & d["known"][:, j]
        lim = max(np.quantile(np.abs(lfc[resp, j]), 0.995), np.abs(lfc[known, j]).max(initial=0)) * 1.1
        ax.axhline(0, color=MUTED, lw=1.1, zorder=1)
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1.1, ls="--", zorder=1)
        for name, color in PROGRAM_GROUPS:
            m = resp & (group == name)
            ax.scatter(lfc[m & ~known, j], absorbed[m & ~known, j], s=9, color=color, alpha=0.6, lw=0, zorder=2)
            ax.scatter(lfc[m & known, j], absorbed[m & known, j], s=46, color=color, edgecolor=INK, lw=1.0, zorder=3)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="TF-only log$_2$ fold change")
        ax.set_aspect("equal")
        frac = absorbed[:, j] / np.where(lfc[:, j] == 0, np.nan, lfc[:, j])
        fk, fo = np.nanmedian(frac[known]), np.nanmedian(frac[resp & ~d["known"][:, j]])
        ax.set_title(f"{pretty(tf)}: absorbed {100 * fk:.0f}% of known,\n{100 * fo:.0f}% of other responses", fontsize=13)
        out[f"Fig5 {pretty(tf)} median fraction absorbed, annotated / other"] = (round(float(fk), 3), round(float(fo), 3))
    np.atleast_1d(axes)[0].set_ylabel("Absorbed by sigma term (log$_2$)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8,
                          label=f"{n} program" if n != "no dominant program" else "No dominant program")
               for n, c in PROGRAM_GROUPS]
    handles.append(plt.Line2D([], [], marker="o", ls="", color="white", markeredgecolor=INK, markersize=9,
                              label="Known target (outlined)"))
    handles += [plt.Line2D([], [], color=MUTED, lw=1.5, ls="--", label="All absorbed (y = x)"),
                plt.Line2D([], [], color=MUTED, lw=1.5, label="None absorbed (y = 0)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4 if len(tfs) > 2 else 3, fontsize=11.5,
               handletextpad=0.3,
               columnspacing=1.2)
    fig.savefig(path)
    plt.close(fig)
    return out
