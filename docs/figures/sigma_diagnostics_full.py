"""Diagnostics for the per-knockdown sigma-factor model (total-count size factors). Run from the repo root:
    python docs/figures/sigma_diagnostics.py
Writes docs/figures/total/fig12{a,b,c}, fig13{a,b,c,d} and fig14{a,b,c,d} and prints the numbers quoted in captions.md.

Inputs (all with total-count size factors):
- results/sigma_programs_total.pt: the sigma mixtures W (control + one per knockdown) and programs P
- results/grn_tf_only_total{,_wald}.pt and results/grn_tf_on_sigma_total_wald.pt: TF effects without and with the
  sigma offset
- results/pathway_pilot/grn_sigma_kd_total{,_wald}.pt: knockdowns of the seven sigma factors themselves
- results/pathway_pilot/grn_intermediates_total_wald.pt and decomposition_total.csv: stress-pathway signatures and
  how much of each broad response they explain (src/pathway_decomposition.py)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import AQUA, BLUE, FILL, INK, INK2, MUTED, ORANGE, ROOT, SIZE, VIOLET, new_figure  # noqa: E402
from pathway_decomposition import _share, cross_fit  # noqa: E402  (src/ is on the path via make_figures)
from regulondb import edge_matrix  # noqa: E402

OUT = ROOT / "docs" / "figures" / "total"
RES = ROOT / "results"
PILOT = RES / "pathway_pilot"
SIGMA_ORDER = ["rpod", "rpos", "rpoh", "rpoe", "rpon", "flia", "feci"]
SIGMA_LABEL = {"rpod": "σ70 RpoD", "rpos": "σ38 RpoS", "rpoh": "σ32 RpoH", "rpoe": "σ24 RpoE",
               "rpon": "σ54 RpoN", "flia": "σ28 FliA", "feci": "σ19 FecI"}
PRETTY = {"spot": "SpoT", "racr": "RacR", "iscr": "IscR", "metj": "MetJ", "pdhr": "PdhR", "fis": "Fis", "crp": "CRP", "fur": "Fur",
          "hns": "H-NS", "ihfa": "IhfA", "lrp": "Lrp", "nrdr": "NrdR", "mqsa": "MqsA", "argr": "ArgR", "arca": "ArcA"}
BROAD = ["racr", "iscr", "metj", "pdhr", "fis", "crp", "fur", "hns", "ihfa", "lrp"]
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cfe0f6", BLUE, "#123f7a"])


def pretty(name):
    if name in PRETTY:
        return PRETTY[name]
    return name[0].upper() + name[1:-1] + name[-1].upper() if len(name) == 4 else name.capitalize()


def load():
    sk = torch.load(RES / "sigma_programs_total.pt", weights_only=False, map_location="cpu")
    genes = list(sk["gene_names"])
    regs = list(sk["regulator_names"])
    order = [sk["sigma_names"].index(s) for s in SIGMA_ORDER]
    P = sk["params"]["P"].numpy().astype(float)[order]            # P_scale is per gene, so it cancels in shares
    S = sk["params"]["sigma_sets"].numpy()[order]
    W = sk["params"]["W"].numpy().astype(float)[:, order]          # row 0: controls, row j + 1: knockdown of TF j

    def frame(path, key):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        return pd.DataFrame(np.asarray(ck[key], dtype=float), index=ck["gene_names"],
                            columns=ck["regulator_names"]).loc[genes]

    tf_ck = torch.load(RES / "grn_tf_only_total.pt", weights_only=False, map_location="cpu")
    effect = pd.DataFrame(tf_ck["state_dict"]["W"].numpy().astype(float), index=tf_ck["gene_names"],
                          columns=tf_ck["regulator_names"]).loc[genes, regs].to_numpy()
    se = frame(RES / "grn_tf_only_total_wald.pt", "se")[regs].to_numpy()
    z0 = np.nan_to_num(frame(RES / "grn_tf_only_total_wald.pt", "z")[regs].to_numpy())
    z1 = np.nan_to_num(frame(RES / "grn_tf_on_sigma_total_wald.pt", "z")[regs].to_numpy())
    gt = edge_matrix(pd.read_csv(ROOT / "data" / "tf_network.csv"), pd.Index(genes), regs)
    allowed = np.ones(gt.shape, bool)
    gi = {g: i for i, g in enumerate(genes)}
    for j, r in enumerate(regs):
        if r in gi:
            allowed[gi[r], j] = False
    kd_ck = torch.load(PILOT / "grn_sigma_kd_total.pt", weights_only=False, map_location="cpu")
    kd_eff = pd.DataFrame(kd_ck["state_dict"]["W"].numpy().astype(float), index=kd_ck["gene_names"],
                          columns=kd_ck["regulator_names"]).loc[genes, SIGMA_ORDER].to_numpy()
    kd_padj = np.nan_to_num(frame(PILOT / "grn_sigma_kd_total_wald.pt", "padj")[SIGMA_ORDER].to_numpy(), nan=1.0)
    kd_z = np.nan_to_num(frame(PILOT / "grn_sigma_kd_total_wald.pt", "z")[SIGMA_ORDER].to_numpy())
    path_padj = np.nan_to_num(frame(PILOT / "grn_intermediates_total_wald.pt", "padj").to_numpy(), nan=1.0)
    path_names = list(torch.load(PILOT / "grn_intermediates_total_wald.pt", weights_only=False)["regulator_names"])
    return dict(genes=np.array(genes), regs=regs, P=P, S=S, W=W, share=P / P.sum(0, keepdims=True),
                effect=effect, se=se, z0=z0, z1=z1, known=np.isfinite(gt) & allowed, allowed=allowed,
                kd_eff=kd_eff, kd_padj=kd_padj, kd_z=kd_z, path_padj=path_padj, path_names=path_names)


# ---------- 1. Learned programs vs the sigma factors they are named after ----------

def fig12a_assignment(d):
    share, S = d["share"], d["S"]
    groups = [(SIGMA_LABEL[s], S[k]) for k, s in enumerate(SIGMA_ORDER)] + [("No annotation", ~S.any(0))]
    M = np.array([share[:, m].mean(1) for _, m in groups])
    fig, ax = new_figure()
    im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for k in range(M.shape[1]):
            ax.text(k, i, f"{M[i, k]:.2f}".lstrip("0") if M[i, k] >= 0.005 else "0", ha="center", va="center",
                    fontsize=11.5, color="white" if M[i, k] > 0.55 else INK2)
    ax.set_xticks(range(7), [SIGMA_LABEL[s].split()[0] for s in SIGMA_ORDER])
    ax.set_yticks(range(len(groups)), [f"{n} ({m.sum():,})" for n, m in groups])
    ax.axhline(6.5, color=INK, lw=1.5)
    ax.set_xlabel("Learned program")
    ax.set_ylabel("Genes annotated to")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Mean share of the gene's\nprogram loadings", fontsize=12.5)
    cb.outline.set_visible(False)
    ax.set_title("Annotated genes follow their sigma factor;\nunannotated genes spread over all programs",
                 fontsize=15)
    fig.savefig(OUT / "fig12a_program_assignment.png")
    plt.close(fig)
    diag = np.diag(M[:7])
    return {"fig12a diagonal share": dict(zip(SIGMA_ORDER, diag.round(2))),
            "fig12a unannotated share": dict(zip(SIGMA_ORDER, M[7].round(2)))}


def fig12b_program_size(d):
    share, S = d["share"], d["S"]
    assigned = share > 0.5
    n_annot = S.sum(1)
    n_both = (assigned & S).sum(1)
    n_other_annot = (assigned & ~S & S.any(0)).sum(1)
    n_unannot = (assigned & ~S.any(0)).sum(1)
    fig, ax = new_figure()
    y = np.arange(7)[::-1]
    h = 0.36
    ax.barh(y + h / 2, n_annot, height=h, color=FILL, label="Annotated to the sigma factor")
    ax.barh(y - h / 2, n_both, height=h, color=BLUE, label="Assigned (share > 0.5), annotated")
    ax.barh(y - h / 2, n_unannot, left=n_both, height=h, color=ORANGE, label="Assigned, no annotation")
    if n_other_annot.any():
        ax.barh(y - h / 2, n_other_annot, left=n_both + n_unannot, height=h, color="#f5b79e",
                label="Assigned, annotated to another σ")
    for yi, a, t in zip(y, n_annot, n_both + n_unannot + n_other_annot):
        ax.text(a + 15, yi + h / 2, f"{a:,}", va="center", fontsize=11.5, color=INK2)
        ax.text(t + 15, yi - h / 2, f"{t:,}", va="center", fontsize=11.5, color=INK2)
    ax.set_yticks(y, [SIGMA_LABEL[s] for s in SIGMA_ORDER])
    ax.set(xlabel="Genes", xlim=(0, n_annot.max() * 1.15))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=11.5)
    ax.set_title("Small programs fill up with unannotated genes", fontsize=15)
    fig.savefig(OUT / "fig12b_program_size.png")
    plt.close(fig)
    return {"fig12b assigned (share > 0.5)": dict(zip(SIGMA_ORDER, assigned.sum(1))),
            "fig12b assigned without annotation": dict(zip(SIGMA_ORDER, n_unannot))}


def fig12c_measured_sigma_knockdowns(d):
    share, genes = d["share"], d["genes"]
    n_resp, rho = [], []
    for k, s in enumerate(SIGMA_ORDER):
        ok = genes != s
        n_resp.append(int((d["kd_padj"][ok, k] < 0.05).sum()))
        rho.append(spearmanr(share[k, ok], d["kd_eff"][ok, k])[0])  # + = gene drops when sigma k is knocked down
    n_resp, rho = np.array(n_resp), np.array(rho)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=SIZE, layout="constrained", sharey=True,
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    fig.get_layout_engine().set(w_pad=0.2, h_pad=0.2)
    y = np.arange(7)[::-1]
    ax1.barh(y, n_resp, color=VIOLET, height=0.62)
    for yi, n in zip(y, n_resp):
        ax1.text(n + 12, yi, f"{n}", va="center", fontsize=12, color=INK2)
    ax1.set_yticks(y, [SIGMA_LABEL[s] for s in SIGMA_ORDER])
    ax1.set(xlabel="Genes changed (adjusted p < 0.05)", xlim=(0, max(n_resp) * 1.2))
    ax1.set_title("Genes changed by the\nsigma-factor knockdown", fontsize=14)
    ax1.grid(axis="y", visible=False)
    ax2.axvline(0, color=MUTED, lw=1.2)
    ax2.scatter(rho, y, s=110, color=VIOLET, zorder=3)
    for yi, r in zip(y, rho):
        ax2.text(r + 0.03, yi, f"{r:+.2f}", va="center", fontsize=12, color=INK2)
    ax2.set(xlim=(-0.3, 0.45), xlabel="Spearman ρ")
    ax2.set_title("Learned program vs\nmeasured response", fontsize=14)
    ax2.grid(axis="y", visible=False)
    fig.savefig(OUT / "fig12c_measured_sigma_knockdowns.png")
    plt.close(fig)
    return {"fig12c genes changed": dict(zip(SIGMA_ORDER, n_resp)), "fig12c rho": dict(zip(SIGMA_ORDER, rho.round(3)))}


# ---------- 2. What the sigma offset changed in the TF effects ----------

def fig13a_z_scatter(d, tfs=("racr", "crp")):
    fig, axes = plt.subplots(1, len(tfs), figsize=SIZE, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.2)
    out = {}
    for ax, tf in zip(axes, tfs):
        j = d["regs"].index(tf)
        ok, known = d["allowed"][:, j], d["known"][:, j]
        x, y = d["z0"][:, j], d["z1"][:, j]
        lim = np.quantile(np.abs(np.r_[x[ok], y[ok]]), 0.999) * 1.05
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=1.2, ls="--", zorder=1)
        ax.scatter(x[ok & ~known], y[ok & ~known], s=6, color="#b9b8b3", alpha=0.6, lw=0, label="Other genes",
                   zorder=2)
        ax.scatter(x[known], y[known], s=22, color=BLUE, alpha=0.9, lw=0, label="Known targets", zorder=3)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Wald z, TF-only")
        ax.set_aspect("equal")
        resp = ok & (np.abs(x) > 3)
        ratio = np.abs(y) / np.maximum(np.abs(x), 1e-12)
        mk, mo = np.median(ratio[resp & known]), np.median(ratio[resp & ~known])
        ax.set_title(f"{pretty(tf)}\nknown ×{mk:.2f} · other ×{mo:.2f}", fontsize=14)
        out[f"fig13a {pretty(tf)} median ratio known/other (|z|>3)"] = (round(float(mk), 3), round(float(mo), 3))
        out[f"fig13a {pretty(tf)} known with |z|>3 before/after"] = (int((resp & known).sum()),
                                                                     int((ok & known & (np.abs(y) > 3)).sum()))
    axes[0].set_ylabel("Wald z, with sigma programs")
    axes[0].legend(loc="upper left", markerscale=2.0, fontsize=11.5)
    fig.savefig(OUT / "fig13a_z_scatter.png")
    plt.close(fig)
    return out


def fig13b_change_known_vs_other(d):
    ok = d["allowed"] & (np.abs(d["z0"]) > 3)
    ratio = np.abs(d["z1"]) / np.maximum(np.abs(d["z0"]), 1e-12)
    groups = [("Known edges", ok & d["known"], BLUE), ("Other pairs", ok & ~d["known"], MUTED)]
    fig, ax = new_figure()
    bins = np.linspace(0, 2, 61)
    out = {}
    for name, m, color in groups:
        r = ratio[m]
        ax.hist(r, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=color)
        ax.hist(r, bins=bins, density=True, histtype="step", lw=2.2, color=color,
                label=f"{name} ({m.sum():,})\nmedian {np.median(ratio[m]):.2f}")
        out[f"fig13b median ratio {name}"] = round(float(np.median(ratio[m])), 3)
        out[f"fig13b IQR {name}"] = np.quantile(ratio[m], [0.25, 0.75]).round(3).tolist()
    ax.axvline(1, color=INK2, lw=1.2, ls="--")
    ax.set(xlabel="|Wald z| with sigma programs ÷ |Wald z| TF-only", ylabel="Density", xlim=(0, 2))
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=12, labelspacing=1.0)
    ax.set_title("Other pairs shrink slightly more than known edges\n(pairs with |z| > 3 in the TF-only fit)",
                 fontsize=15)
    fig.savefig(OUT / "fig13b_change_known_vs_other.png")
    plt.close(fig)
    out["fig13b spearman of |z| over all pairs"] = round(spearmanr(np.abs(d["z0"][d["allowed"]]),
                                                                   np.abs(d["z1"][d["allowed"]]))[0], 3)
    return out


def _top_counts(z, known, allowed, k, n_tfs):
    g, j = np.nonzero(allowed)
    order = np.argsort(-np.abs(z[allowed]), kind="stable")[:k]
    tf_idx, is_known = j[order], known[g[order], j[order]]
    counts = np.bincount(tf_idx, minlength=z.shape[1])
    hits = np.bincount(tf_idx, weights=is_known, minlength=z.shape[1]).astype(int)
    return counts, hits, set(zip(g[order], j[order]))


def fig13c_top_pairs_before_after(d, k=1000, n_tfs=8):
    c0, h0, top0 = _top_counts(d["z0"], d["known"], d["allowed"], k, n_tfs)
    c1, h1, top1 = _top_counts(d["z1"], d["known"], d["allowed"], k, n_tfs)
    top = np.argsort(-c0)[:n_tfs]
    fig, ax = new_figure()
    y = np.arange(n_tfs)[::-1]
    h = 0.36
    ax.barh(y + h / 2, c0[top], height=h, color=FILL)
    ax.barh(y + h / 2, h0[top], height=h, color=BLUE)
    ax.barh(y - h / 2, c1[top], height=h, color="#d6d0f5")
    ax.barh(y - h / 2, h1[top], height=h, color=VIOLET)
    for yi, t in zip(y, top):
        ax.text(c0[t] + 3, yi + h / 2, f"{h0[t]} of {c0[t]}", va="center", fontsize=11, color=INK2)
        ax.text(c1[t] + 3, yi - h / 2, f"{h1[t]} of {c1[t]}", va="center", fontsize=11, color=INK2)
    ax.set_yticks(y, [pretty(d["regs"][t]) for t in top])
    ax.set(xlim=(0, max(c0[top].max(), c1[top].max()) * 1.3),
           xlabel=f"TF–gene pairs among the top {k:,} (known edges in colour)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=BLUE, label="TF-only"), Patch(color=VIOLET, label="With sigma programs")],
              loc="lower right")
    ax.set_title(f"The same TFs fill the top {k:,} pairs", fontsize=15)
    fig.savefig(OUT / "fig13c_top_pairs_before_after.png")
    plt.close(fig)
    return {"fig13c top-k overlap": len(top0 & top1), "fig13c known in top k": f"{h0.sum()} -> {h1.sum()}",
            "fig13c top 5 TFs pairs": f"{c0[top[:5]].sum()} -> {c1[top[:5]].sum()}"}


# ---------- 3. Sigma programs vs the stress pathways behind the shared responses ----------

def sigma_explained(d, tfs):
    X = (d["W"][0][:, None] * d["P"] / (d["W"][0] @ d["P"])).T  # genes x 7: control-mixture shares
    rows = {}
    for tf in tfs:
        j = d["regs"].index(tf)
        s = d["se"][:, j]
        ok = np.isfinite(s) & (s > 0) & d["allowed"][:, j]
        y, w = d["effect"][ok, j], 1 / s[ok] ** 2
        pred, _ = cross_fit(X[ok], y, w, np.logspace(-6, -1, 11), seed=0)
        rows[tf] = _share(y, pred, w)
    return pd.Series(rows)


def fig14a_variance_explained(d):
    path = pd.read_csv(PILOT / "decomposition_total.csv", index_col="tf")
    tfs = [t for t in BROAD if t in path.index]
    sig = sigma_explained(d, tfs)
    pw = path.loc[tfs, "explained_heldout"]
    order = pw.sort_values(ascending=False).index
    fig, ax = new_figure()
    x = np.arange(len(order))
    w = 0.38
    ax.bar(x - w / 2, 100 * sig[order], width=w, color=VIOLET, label="7 sigma programs")
    ax.bar(x + w / 2, 100 * pw[order], width=w, color=AQUA, label="22 stress-pathway knockdowns")
    ax.set_xticks(x, [pretty(t) for t in order])
    ax.set(ylabel="Share of the knockdown\nresponse explained (%)", ylim=(0, 65))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Stress pathways explain more of each broad response", fontsize=15)
    fig.savefig(OUT / "fig14a_variance_explained.png")
    plt.close(fig)
    return {"fig14a sigma": sig[order].round(3).to_dict(), "fig14a pathways": pw[order].round(3).to_dict(),
            "fig14a pathway > sigma": f"{int((pw[order] > sig[order]).sum())} of {len(order)}",
            "fig14a medians sigma/pathway": (round(float(sig.median()), 3), round(float(pw.median()), 3))}


def fig14b_pathway_composition(d, min_genes=100):
    S = d["S"]
    alt = S[1:].any(0)
    cats = [("σ70 only", S[0] & ~alt, BLUE), ("σ70 + alternative", S[0] & alt, "#8fb6ea"),
            ("Alternative only", alt & ~S[0], VIOLET), ("No annotation", ~S.any(0), FILL)]
    names = {"spot": "SpoT (ppGpp)", "reca": "RecA (SOS)", "mqsa": "MqsA (toxin–antitoxin)",
             "dksa": "DksA (ppGpp)", "rela": "RelA (ppGpp)", "rssb": "RssB (σS turnover)",
             "rpoe": "RpoE (envelope)", "cpxa": "CpxA (envelope)", "rcsb": "RcsB (capsule)"}
    rows = [("All genes", np.ones(len(d["genes"]), bool))]
    for k, n in enumerate(d["path_names"]):
        m = d["path_padj"][:, k] < 0.05
        if n in names and m.sum() >= min_genes:
            rows.append((f"{names[n]}: {m.sum():,}", m))
    fig, ax = new_figure()
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    out = {}
    for cname, cm, color in cats:
        frac = np.array([(m & cm).sum() / m.sum() for _, m in rows])
        ax.barh(y, 100 * frac, left=100 * left, color=color, height=0.66, label=cname)
        for yi, l, f in zip(y, left, frac):
            if f > 0.07:
                ax.text(100 * (l + f / 2), yi, f"{100 * f:.0f}", ha="center", va="center", fontsize=11,
                        color="white" if color in (BLUE, VIOLET) else INK2)
        left += frac
        out[f"fig14b {cname}"] = dict(zip([r for r, _ in rows], frac.round(2)))
    ax.set_yticks(y, [r for r, _ in rows])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set(xlim=(0, 100), xlabel="Share of the genes (%)")
    ax.grid(axis="y", visible=False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=12, handlelength=1.0,
               columnspacing=1.2)
    fig.suptitle("Stress-pathway genes have the genome's sigma mix", fontsize=15,
                 fontweight="bold")
    fig.savefig(OUT / "fig14b_pathway_sigma_composition.png")
    plt.close(fig)
    return out


def fig14c_mixture_shifts(d, n_show=12):
    W = d["W"]
    dW = W[1:] - W[0]
    tv = np.abs(dW).sum(1) / 2
    top = np.argsort(-tv)[:n_show]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=SIZE, layout="constrained", gridspec_kw={"width_ratios": [1, 1.5]})
    fig.get_layout_engine().set(w_pad=0.2, h_pad=0.2)
    ax1.hist(100 * tv, bins=np.linspace(0, 100 * tv.max() * 1.02, 30), color=VIOLET)
    ax1.set(xlabel="Mixture shift from controls (%)", ylabel="Knockdowns")
    ax1.axvline(100 * np.median(tv), color=INK2, ls="--", lw=1.2)
    ax1.text(100 * np.median(tv) + 3, ax1.get_ylim()[1] * 0.75, f"median {100 * np.median(tv):.1f}%", fontsize=11.5,
             color=INK2)
    ax1.set_title(f"All {len(tv)} knockdowns", fontsize=14)
    ax1.grid(axis="x", visible=False)
    lim = np.abs(dW[top]).max()
    im = ax2.imshow(dW[top], cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax2.set_xticks(range(7), [SIGMA_LABEL[s].split()[0] for s in SIGMA_ORDER])
    ax2.set_yticks(range(n_show), [f"{pretty(d['regs'][t])} ({100 * tv[t]:.0f}%)" for t in top], fontsize=11.5)
    ax2.tick_params(length=0)
    ax2.grid(False)
    for s in ax2.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax2, shrink=0.9, pad=0.02)
    cb.set_label("Change in mixture weight", fontsize=12)
    cb.outline.set_visible(False)
    ax2.set_title("Largest shifts: σ19 → σ54", fontsize=14, loc="right")
    fig.savefig(OUT / "fig14c_mixture_shifts.png")
    plt.close(fig)
    return {"fig14c median shift": round(float(np.median(tv)), 4),
            "fig14c 90th percentile": round(float(np.quantile(tv, 0.9)), 4),
            "fig14c top": {pretty(d["regs"][t]): dict(zip(SIGMA_ORDER, dW[t].round(3))) for t in top[:5]},
            "fig14c control mixture": dict(zip(SIGMA_ORDER, W[0].round(3)))}


def fig14d_response_vs_pathway(d, tfs=("pdhr", "crp"), pathway="spot"):
    ck = torch.load(PILOT / "grn_intermediates_total.pt", weights_only=False, map_location="cpu")
    sig = pd.DataFrame(ck["state_dict"]["W"].numpy().astype(float), index=ck["gene_names"],
                       columns=ck["regulator_names"]).loc[list(d["genes"]), pathway].to_numpy()
    pz = np.nan_to_num(np.asarray(torch.load(PILOT / "grn_intermediates_total_wald.pt", weights_only=False)["z"]))
    pz = pz[:, list(ck["regulator_names"]).index(pathway)]
    S = d["S"]
    alt = S[1:].any(0)
    cats = [("No sigma annotation", ~S.any(0), "#b9b8b3"), ("σ70 only", S[0] & ~alt, BLUE),
            ("Alternative σ (± σ70)", alt, ORANGE)]
    fig, axes = plt.subplots(1, len(tfs), figsize=SIZE, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.2)
    out = {}
    for ax, tf in zip(axes, tfs):
        j = d["regs"].index(tf)
        m = d["allowed"][:, j] & ((np.abs(d["z0"][:, j]) > 3) | (np.abs(pz) > 3))
        x, y = -sig / np.log(2), -d["effect"][:, j] / np.log(2)          # log2 fold change in each knockdown
        for name, cm, color in cats:
            k = m & cm
            ax.scatter(x[k], y[k], s=9, color=color, alpha=0.75, lw=0, label=name)
        r = np.corrcoef(x[m], y[m])[0, 1]
        rk = {name: np.corrcoef(x[m & cm], y[m & cm])[0, 1] for name, cm, _ in cats}
        lim = np.quantile(np.abs(np.r_[x[m], y[m]]), 0.995) * 1.05
        ax.axhline(0, color=MUTED, lw=1)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel=f"log2 FC, {pretty(pathway)} knockdown")
        ax.set_aspect("equal")
        ax.set_title(f"{pretty(tf)} knockdown: r = {r:.2f}", fontsize=14)
        out[f"fig14d {pretty(tf)} vs {pretty(pathway)} r (all / by class)"] = (round(r, 2), {k: round(v, 2) for k, v in rk.items()},
                                                                       int(m.sum()))
    axes[0].set_ylabel("log2 FC, TF knockdown")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, markerscale=2.5,
               fontsize=12, handletextpad=0.3)
    fig.savefig(OUT / "fig14d_response_vs_pathway.png")
    plt.close(fig)
    return out


# Dominant program per gene, used to colour fig13d. Programs are in SIGMA_ORDER: rpod, rpos, rpoh, rpoe, rpon, flia, feci.
PROGRAM_GROUPS = [("σ70", BLUE), ("σ54", ORANGE), ("σ19", VIOLET), ("Other alternative σ", AQUA),
                  ("no dominant program", "#b9b8b3")]


def _program_group(d):
    """Group each gene by the program that carries most of its baseline under the control mixture (share > 0.5)."""
    share = d["W"][0][:, None] * d["P"] / (d["W"][0] @ d["P"])
    names = np.array(["σ70", "Other alternative σ", "Other alternative σ", "Other alternative σ", "σ54",
                      "Other alternative σ", "σ19"])
    return np.where(share.max(0) > 0.5, names[share.argmax(0)], "no dominant program")


def fig13d_absorbed_by_program(d, tfs=("racr", "iscr", "crp"), out_name="fig13d_absorbed_by_program"):
    """What the sigma term took from each knockdown response, gene by gene.

    x: the TF-only log2 fold change. y: the log2 change that the fitted sigma term contributes to the same
    knockdown relative to the controls, log2(W_r P_g / W_0 P_g). On y = 0 the sigma term absorbed nothing
    and the whole response stays in the TF effect; on y = x it absorbed all of it. Responding genes only
    (|z| > 3 in the TF-only fit).
    """
    W, P = d["W"], d["P"]
    absorbed = np.log2((W[1:] @ P) / (W[0] @ P)).T          # genes x TFs (row j + 1 of W is knockdown j)
    lfc = -d["effect"] / np.log(2)                           # TF-only log2 fold change
    ok = d["allowed"] & np.isfinite(d["se"])
    group = _program_group(d)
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
        out[f"fig13d {pretty(tf)} responding genes by program"] = {n: int((resp & (group == n)).sum())
                                                                    for n, _ in PROGRAM_GROUPS}
        out[f"fig13d {pretty(tf)} known targets by program"] = {n: int((known & (group == n)).sum())
                                                                 for n, _ in PROGRAM_GROUPS if (known & (group == n)).any()}
        out[f"fig13d {pretty(tf)} median shift by program (log2)"] = {
            n: round(float(np.median(absorbed[resp & (group == n), j])), 2)
            for n, _ in PROGRAM_GROUPS if (resp & (group == n)).any()}
        out[f"fig13d {pretty(tf)} median absorbed fraction known/other"] = (round(float(fk), 3), round(float(fo), 3))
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
    fig.savefig(OUT / f"{out_name}.png")
    plt.close(fig)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    d = load()
    stats = {}
    for fn in (fig12a_assignment, fig12b_program_size, fig12c_measured_sigma_knockdowns, fig13a_z_scatter,
               fig13b_change_known_vs_other, fig13c_top_pairs_before_after, fig13d_absorbed_by_program,
               lambda d: fig13d_absorbed_by_program(d, ("racr", "iscr"), "fig13d_absorbed_racr_iscr"),
               fig14a_variance_explained,
               fig14b_pathway_composition, fig14c_mixture_shifts, fig14d_response_vs_pathway):
        stats.update(fn(d))
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
