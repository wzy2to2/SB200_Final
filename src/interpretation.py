"""Biological interpretation of the TF-only Wald model.

Shared code for notebooks/case_studies.ipynb, notebooks/edge_attribution.ipynb and
the figure notebooks in reproducibility/.

Model. The default fit is results/grn_tf_only_total.pt (total-count size
factors) with its Wald scores results/grn_tf_only_total_wald.pt; load_model
accepts other paths. Its edge weight W[g, j] = a_j G_jg is the drop in log mu_g (natural log) when TF j is knocked down, so a positive
weight means activation. DESeq2's -log2FC has the same orientation, and a
RegulonDB repression (function -1) is expected to give a negative weight.
The eligible universe is every TF-gene pair with a finite Wald z, excluding
self pairs: 731,910 pairs.

Edge attribution. Matrices are gene by regulator. Reference tables use the
columns ``regulator`` and ``target``; names must match the matrix axes.
Direct, polar_effect, indirect and srna are pair-based. Sigmulon and ppgpp
are target-based. Missing reference tables are omitted, not treated as negative
evidence. Other-TF routes use the loose standard of the original analysis.
The attribution functions are copied from
grn_inference/src/grn_inference/edge_attribution.py (commit 752ac8c); the
reference networks other than the direct one are in data/reference/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"
MODEL_PATH = ROOT / "results" / "grn_tf_only_total.pt"
WALD_PATH = ROOT / "results" / "grn_tf_only_total_wald.pt"
DIRECT_PATH = DATA_DIR / "tf_network.csv"
DESEQ_PATH = ROOT / "results" / "deseq2.csv"
LN2 = np.log(2.0)

REFERENCE_PATHS = {
    "direct": DIRECT_PATH,
    "polar_effect": REFERENCE_DIR / "polar_effect.csv",
    "indirect": REFERENCE_DIR / "tf_indirect_network.csv",
    "srna": REFERENCE_DIR / "tf_srna_network.csv",
    "sigmulon": REFERENCE_DIR / "sigma_factor_program_no_rpoD.csv",
    "ppgpp": REFERENCE_DIR / "ppgpp_network.csv",
    "stress_downstream": REFERENCE_DIR / "stress_downstream_network.csv",
}

PAIR_CATEGORIES = ("direct", "polar_effect", "indirect", "srna")
TARGET_CATEGORIES = ("sigmulon", "ppgpp", "stress_downstream")
DEFAULT_PRIORITY = (
    "direct", "polar_effect", "indirect", "srna", "sigmulon", "ppgpp",
    "stress_downstream", "direct_other", "indirect_other",
)

# Priority, labels and colours used by the attribution figures.
PRIORITY = ["direct", "indirect", "polar_effect", "ppgpp", "sigmulon", "stress_downstream"]
CATEGORIES = PRIORITY + ["unexplained"]
LABELS = {"direct": "TF direct", "indirect": "TF indirect", "polar_effect": "Polar effect",
          "sigmulon": "Sigmulon", "ppgpp": "ppGpp", "stress_downstream": "Stress downstream",
          "unexplained": "Unexplained"}
COLORS = {"direct": "#4BA268", "indirect": "#4C78A8", "polar_effect": "#79B2A0",
          "sigmulon": "#F58518", "ppgpp": "#E45756", "stress_downstream": "#ECA82C",
          "unexplained": "#BDBDBD"}
TARGET_COLOR = "#b22222"
HIST_COLOR = "#4c78a8"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_model(model_path=MODEL_PATH, wald_path=WALD_PATH):
    """Return effects, Wald statistics and the eligible mask (genes x TFs)."""
    import torch

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    wald = torch.load(wald_path, map_location="cpu", weights_only=False)
    if list(ckpt["gene_names"]) != list(wald["gene_names"]) or \
            list(ckpt["regulator_names"]) != list(wald["regulator_names"]):
        raise ValueError("Model and Wald files have different gene or TF order")
    genes = pd.Index(ckpt["gene_names"], name="target")
    regulators = pd.Index(ckpt["regulator_names"], name="TF")
    effect = ckpt["state_dict"]["W"].numpy().astype(float)
    z = np.asarray(wald["z"], dtype=float)
    se = np.asarray(wald["se"], dtype=float)
    padj = np.asarray(wald["padj"], dtype=float)
    if effect.shape != z.shape or effect.shape != (len(genes), len(regulators)):
        raise ValueError("Unexpected matrix shapes")
    eligible = np.isfinite(z) & (genes.to_numpy()[:, None] != regulators.to_numpy()[None, :])
    return {"genes": genes, "regulators": regulators, "effect": effect,
            "W_log2": effect / LN2, "se": se, "z": z, "padj": padj,
            "eligible": eligible}


def load_direct():
    """RegulonDB direct network (confirmed/strong evidence), regulator/target/function."""
    ref = pd.read_csv(DIRECT_PATH)
    if ref.duplicated(["regulator", "target"]).any():
        raise ValueError("Duplicate reference pairs")
    return ref


def load_deseq():
    """DESeq2 significant results (padj <= 0.05), non-self rows only."""
    de = pd.read_csv(DESEQ_PATH)
    if de.duplicated(["TF", "target"]).any():
        raise ValueError("Duplicate DESeq2 pairs")
    return de.loc[de["TF"] != de["target"]].reset_index(drop=True)


def pair_table(model, reference, deseq):
    """Long table of eligible pairs with model, reference and DESeq2 columns.

    rank_z ranks genes within each TF by |z| (1 = strongest, ties by gene name).
    """
    gi, tj = np.nonzero(model["eligible"])
    pairs = pd.DataFrame({
        "TF": model["regulators"].to_numpy()[tj],
        "target": model["genes"].to_numpy()[gi],
        "W_log2": model["W_log2"][gi, tj],
        "z": model["z"][gi, tj],
        "padj": model["padj"][gi, tj],
    })
    pairs["abs_z"] = pairs["z"].abs()
    pairs = pairs.sort_values(["TF", "abs_z", "target"], ascending=[True, False, True])
    pairs["rank_z"] = pairs.groupby("TF").cumcount() + 1
    pairs = pairs.merge(
        reference[["regulator", "target", "function"]].rename(
            columns={"regulator": "TF", "function": "reference_sign"}),
        on=["TF", "target"], how="left", validate="one_to_one")
    pairs["reference"] = pairs["reference_sign"].notna()
    pairs = pairs.merge(
        deseq[["TF", "target", "log2FC", "padj"]].rename(columns={"padj": "de_padj"}),
        on=["TF", "target"], how="left", validate="one_to_one")
    pairs["de_reported"] = pairs["de_padj"].notna()
    pairs["de_effect"] = -pairs["log2FC"]
    return pairs.reset_index(drop=True)


def global_order(model, score):
    """Flat indices of eligible pairs sorted by decreasing |score| (stable, row-major ties)."""
    flat = np.flatnonzero(model["eligible"])
    order = np.argsort(-np.abs(score.ravel()[flat]), kind="stable")
    return flat[order]


def reference_matrix(model, direct):
    """Boolean genes x TFs matrix of RegulonDB direct edges within the eligible universe."""
    genes, regulators = model["genes"], model["regulators"]
    ref = np.zeros(model["eligible"].shape, dtype=bool)
    d = direct.loc[direct["regulator"].isin(regulators) & direct["target"].isin(genes)]
    ref[genes.get_indexer(d["target"]), regulators.get_indexer(d["regulator"])] = True
    return ref & model["eligible"]


def normalized_z(model):
    """Per-TF normalised score z / ||z_j|| (norm over eligible genes)."""
    z = model["z"]
    norm = np.sqrt(np.nansum(np.where(model["eligible"], z, 0) ** 2, axis=0, keepdims=True))
    return z / norm


def global_rank(model, score):
    """Genes x TFs matrix of global ranks (1 = largest |score|) over eligible pairs; NaN elsewhere."""
    order = global_order(model, score)
    rank = np.full(model["eligible"].size, np.nan)
    rank[order] = np.arange(1, len(order) + 1)
    return rank.reshape(model["eligible"].shape)


def topk_composition(model, ref_matrix, order, k, padj=0.05):
    """Per-TF counts of the top-k pairs of a global ordering.

    Columns: pairs, known (RegulonDB), known_frac, share_of_topk, sig_targets
    (genes with padj below the threshold) and regulon_size. Sorted by pairs, ties by TF name.
    """
    eligible, regulators = model["eligible"], model["regulators"]
    n_sig = pd.Series(((model["padj"] < padj) & eligible).sum(0), index=regulators)
    n_ref = pd.Series(ref_matrix.sum(0), index=regulators)
    sel = order[:k]
    _, tj = np.unravel_index(sel, eligible.shape)
    df = pd.DataFrame({"TF": regulators.to_numpy()[tj], "known": ref_matrix.ravel()[sel]})
    out = df.groupby("TF").agg(pairs=("known", "size"), known=("known", "sum"))
    out["known_frac"] = out["known"] / out["pairs"]
    out["share_of_topk"] = out["pairs"] / k
    out["sig_targets"] = n_sig.reindex(out.index)
    out["regulon_size"] = n_ref.reindex(out.index)
    # groupby sorts by TF name, so the stable sort breaks ties alphabetically.
    return out.sort_values("pairs", ascending=False, kind="stable")


def top_k_weights(model, order, k):
    """W (log2 scale) restricted to the top-k pairs of a global ordering, zero elsewhere."""
    sel = np.zeros(model["eligible"].size, dtype=bool)
    sel[order[:k]] = True
    return np.where(sel.reshape(model["eligible"].shape), model["W_log2"], 0.0)


def attribute(weights, model, networks, priority=PRIORITY):
    """Annotate and summarise the nonzero edges of a genes x TFs weight matrix.

    Returns (edges, overall, per_regulator) as summarize_attribution does.
    """
    edges = annotate_edges(weights, model["genes"], model["regulators"], networks,
                           attribution_types=priority)
    return summarize_attribution(edges, networks["direct"], model["genes"],
                                 priority_order=priority,
                                 regulator_names=list(model["regulators"]))


# ---------------------------------------------------------------------------
# Edge attribution (copied from grn_inference, commit 752ac8c)
# ---------------------------------------------------------------------------

def load_reference_networks(reference_paths=None):
    """Load available prepared reference tables; direct ground truth is required.

    Edit REFERENCE_PATHS as the prepared references become available, or pass
    a mapping to use a different set of paths. Missing optional tables are
    omitted so they are not mistaken for negative evidence.
    """
    paths = REFERENCE_PATHS if reference_paths is None else reference_paths
    networks = {name: pd.read_csv(path) for name, path in paths.items()
                if name == "direct" or Path(path).exists()}
    return networks


def annotate_edges(edge_matrix, gene_names, regulator_names, networks,
                   attribution_types=None):
    """Annotate every finite nonzero edge using the supplied reference tables.

    ``networks`` maps category names to data frames with regulator/target
    columns. The direct table is required and is also the ground truth.
    ``attribution_types`` selects categories from DEFAULT_PRIORITY, for example
    ["direct", "indirect", "ppgpp"]. If omitted, annotate all categories
    whose reference tables are available. Category names do not include the
    ``is_`` prefix used in the resulting flag columns.
    Sigmulon regulator names identify individual sigma factors; rpoD should be
    removed during reference preparation if it is to be excluded.

    Other-TF flags use predicted targets that are not direct targets of the
    original regulator as candidate mediators. Loose indirect routes need not
    have every intermediate TF among the predicted targets. The independent
    flags retain overlapping explanations before priority is applied.
    """
    matrix = np.asarray(edge_matrix)
    gene_names = pd.Index(gene_names)
    regulator_names = pd.Index(regulator_names)
    if matrix.shape != (len(gene_names), len(regulator_names)):
        raise ValueError("edge_matrix must have shape (n_genes, n_regulators)")
    if gene_names.has_duplicates or regulator_names.has_duplicates:
        raise ValueError("gene_names and regulator_names must be unique")
    if "direct" not in networks:
        raise ValueError("networks must contain the direct ground-truth table")
    unknown = set(networks) - set(PAIR_CATEGORIES + TARGET_CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown reference categories: {sorted(unknown)}")

    available = set(networks) | {"direct_other"}
    if "indirect" in networks:
        available.add("indirect_other")
    if attribution_types is None:
        attribution_types = [category for category in DEFAULT_PRIORITY if category in available]
    else:
        attribution_types = list(attribution_types)
        unknown = set(attribution_types) - set(DEFAULT_PRIORITY)
        if unknown:
            raise ValueError(f"Unknown attribution categories: {sorted(unknown)}")
        missing = set(attribution_types) - available
        if missing:
            raise ValueError(f"Reference categories not supplied: {sorted(missing)}")

    gene_index, regulator_index = np.nonzero(np.isfinite(matrix) & (matrix != 0))
    edges = pd.DataFrame({
        "regulator": regulator_names.to_numpy()[regulator_index],
        "target": gene_names.to_numpy()[gene_index],
        "weight": matrix[gene_index, regulator_index],
    })
    pairs = pd.MultiIndex.from_frame(edges[["regulator", "target"]])
    for category in PAIR_CATEGORIES:
        if category in attribution_types:
            reference_pairs = pd.MultiIndex.from_frame(
                networks[category][["regulator", "target"]].dropna().drop_duplicates()
            )
            edges[f"is_{category}"] = pairs.isin(reference_pairs)
    for category in TARGET_CATEGORIES:
        if category in attribution_types:
            edges[f"is_{category}"] = edges["target"].isin(networks[category]["target"])
    if "sigmulon" in attribution_types:
        for sigma, group in networks["sigmulon"].dropna(subset=["regulator"]).groupby("regulator"):
            edges[f"is_sigmulon_{sigma}"] = edges["target"].isin(group["target"])

    direct = networks["direct"][["regulator", "target"]].dropna().drop_duplicates()
    is_direct = pairs.isin(pd.MultiIndex.from_frame(direct))
    if "direct_other" in attribution_types:
        edges["is_direct_other"] = False
    if "indirect_other" in attribution_types:
        edges["is_indirect_other"] = False
    if {"direct_other", "indirect_other"} & set(attribution_types):
        for regulator, group in edges.groupby("regulator", sort=False):
            mediators = set(group.loc[~is_direct[group.index], "target"]) - {regulator}
            if "direct_other" in attribution_types:
                direct_targets = direct.loc[direct["regulator"].isin(mediators), "target"]
                edges.loc[group.index, "is_direct_other"] = group["target"].isin(direct_targets)
            if "indirect_other" in attribution_types:
                indirect = networks["indirect"]
                indirect_targets = indirect.loc[indirect["regulator"].isin(mediators), "target"]
                edges.loc[group.index, "is_indirect_other"] = group["target"].isin(indirect_targets)
    return edges


def summarize_attribution(edges, direct_network, gene_names, priority_order=None,
                          regulator_names=None):
    """Assign exclusive explanations and summarize overall and by regulator.

    Only categories in priority_order contribute to explained fractions. The
    ground-truth lists include all direct reference targets in gene_names,
    including those absent from predictions. Fractions are NaN for empty
    regulons. Return annotated edges, overall table and regulon table.
    """
    if priority_order is None:
        priority_order = [c for c in DEFAULT_PRIORITY if f"is_{c}" in edges]
    priority_order = list(priority_order)
    if len(priority_order) != len(set(priority_order)):
        raise ValueError("priority_order contains duplicate categories")
    missing = [c for c in priority_order if f"is_{c}" not in edges]
    if missing:
        raise ValueError(f"Reference categories were not annotated: {missing}")
    result = edges.copy()
    result["primary_category"] = "unexplained"
    for category in priority_order:
        selected = result["primary_category"].eq("unexplained") & result[f"is_{category}"]
        result.loc[selected, "primary_category"] = category
    result["is_explained"] = result["primary_category"].ne("unexplained")
    categories = priority_order + ["unexplained"]

    def counts(group):
        category_counts = group["primary_category"].value_counts()
        n = len(group)
        row = {"n_predicted_edges": n, "n_explained": int(group["is_explained"].sum()),
               "explained_fraction": group["is_explained"].mean() if n else np.nan}
        for category in categories:
            count = int(category_counts.get(category, 0))
            row[f"n_{category}"] = count
            row[f"frac_{category}"] = count / n if n else np.nan
        return row

    overall = pd.DataFrame([counts(result)])
    if regulator_names is None:
        regulator_names = result["regulator"].drop_duplicates()
    reference = direct_network.loc[direct_network["target"].isin(gene_names)]
    rows = []
    for regulator in regulator_names:
        group = result.loc[result["regulator"].eq(regulator)]
        truth = set(reference.loc[reference["regulator"].eq(regulator), "target"])
        recovered = truth & set(group["target"])
        rows.append({"regulator": regulator, **counts(group),
                     "n_ground_truth": len(truth),
                     "n_ground_truth_recovered": len(recovered),
                     "ground_truth_targets": sorted(truth),
                     "recovered_ground_truth_targets": sorted(recovered),
                     "missed_ground_truth_targets": sorted(truth - recovered)})
    return result, overall, pd.DataFrame(rows)


def target_set_enrichment(edges, gene_names, sigmulon=None, ppgpp=None,
                          tested_targets=None, regulator_names=None):
    """Test predicted targets for sigma/ppGpp enrichment using hypergeometric tests.

    By default gene_names is the common background. A regulator-to-iterable
    mapping in tested_targets supplies per-regulator tested backgrounds.
    The Benjamini-Hochberg correction covers all returned tests together.
    """
    gene_sets = {}
    if sigmulon is not None:
        gene_sets.update({f"sigmulon:{sigma}": set(group["target"].dropna())
                          for sigma, group in sigmulon.groupby("regulator")})
    if ppgpp is not None:
        gene_sets["ppgpp"] = set(ppgpp["target"].dropna())
    if regulator_names is None:
        regulator_names = edges["regulator"].drop_duplicates()
    universe = set(gene_names)
    rows = []
    for regulator in regulator_names:
        background = universe if tested_targets is None else universe & set(tested_targets[regulator])
        targets = set(edges.loc[edges["regulator"].eq(regulator), "target"]) & background
        for name, gene_set in gene_sets.items():
            present = gene_set & background
            overlap = len(targets & present)
            target_fraction = overlap / len(targets) if targets else np.nan
            background_fraction = len(present) / len(background) if background else np.nan
            rows.append({"regulator": regulator, "gene_set": name,
                         "n_background": len(background), "n_targets": len(targets),
                         "n_gene_set": len(present), "n_overlap": overlap,
                         "target_fraction": target_fraction,
                         "background_fraction": background_fraction,
                         "fold_enrichment": (target_fraction / background_fraction
                                             if targets and present else np.nan),
                         "p_value": (hypergeom.sf(overlap - 1, len(background), len(present), len(targets))
                                     if background and targets and present else 1.0)})
    columns = ["regulator", "gene_set", "n_background", "n_targets", "n_gene_set",
               "n_overlap", "target_fraction", "background_fraction", "fold_enrichment", "p_value"]
    result = pd.DataFrame(rows, columns=columns)
    result["q_value"] = false_discovery_control(result["p_value"].to_numpy(), method="bh") if len(result) else pd.Series(dtype=float)
    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def mark_targets(ax, values, labels, counts, edges, color=TARGET_COLOR):
    """Ticks under a histogram for each value, with labels spread across the panel top."""
    ymin = ax.get_ylim()[0]
    for v in values:
        ax.plot([v, v], [ymin, ymin * 1.8], color=color, lw=1.5, clip_on=False)
    order = np.argsort(values)
    n = len(order)
    for k, idx in enumerate(order):
        v = values[idx]
        b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(counts) - 1)
        tx = 0.06 + 0.6 * k / max(n - 1, 1) if n > 1 else 0.3
        ty = 0.92 - 0.13 * (k % 2)
        ax.annotate(labels[idx], xy=(v, max(counts[b], 1)), xytext=(tx, ty),
                    textcoords="axes fraction", color=color, fontsize=9,
                    arrowprops={"arrowstyle": "->", "color": color, "lw": 0.8})


def plot_tf_distribution(ax, pairs, tf, column, xlabel, n_label=8, sig_lines=False, bins=100):
    """Histogram (log counts) of one TF's values over all eligible genes, RegulonDB targets marked.

    The n_label strongest known targets (by within-TF |z| rank) are labelled; the
    rest get ticks only. With sig_lines, dashed lines mark the smallest |z| that
    reaches padj < 0.05 for this TF.
    """
    group = pairs.loc[pairs["TF"].eq(tf)]
    ref = group.loc[group["reference"]].sort_values("rank_z")
    counts, edges, _ = ax.hist(group[column], bins=bins, color=HIST_COLOR, alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylim(0.6, counts.max() * 8)
    ax.axvline(0, color="black", lw=0.6)
    sig = group.loc[group["padj"] < 0.05, "abs_z"]
    if sig_lines and len(sig):
        for s in (-1, 1):
            ax.axvline(s * sig.min(), color="#555555", lw=0.8, ls="--",
                       label=f"padj < 0.05 (|z| ≥ {sig.min():.2f})" if s == 1 else None)
    shown = ref.head(n_label)
    mark_targets(ax, shown[column].to_numpy(), shown["target"].tolist(), counts, edges)
    for v in ref[column].iloc[n_label:]:
        ax.plot([v, v], [0.6, 1.1], color=TARGET_COLOR, lw=1.5)
    ax.set(xlabel=xlabel)
    return len(ref)


def stacked_fraction_bar(ax, fractions, label, categories=CATEGORIES, min_text=0.03):
    """One stacked bar of category fractions at x = 0, with in-bar percentages."""
    bottom = 0.0
    for c in categories:
        v = fractions[c]
        ax.bar(0, v, bottom=bottom, color=COLORS[c], label=f"{LABELS[c]} ({v:.1%})", width=0.8)
        if v >= min_text:
            ax.text(0, bottom + v / 2, f"{v:.1%}", ha="center", va="center", fontsize=10)
        bottom += v
    ax.set_xticks([0], [label])
    ax.set_xlim(-0.55, 0.55)
