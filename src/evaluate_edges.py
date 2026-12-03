"""Score fitted networks against RegulonDB on the full and the held-out reference.

Run from the repo root:
    python src/evaluate_edges.py results/grn_tf_only_total.pt results/grn_kd_zero_prior.pt \
        --out results/edge_metrics.csv

Scopes (candidates never include self-regulation):
  full        all reference edges (data/tf_network.csv) against all other pairs.
              Edges used by a G prior are included, so prior fits are optimistic.
  holdout     test edges of the per-TF signed-edge split (src/g_prior.py, --split_seed)
              against unannotated pairs; all other known edges and dCas9 / TetR are removed.
  validation  the split's validation edges, the same way (for choosing hyperparameters).
  holdout_np, validation_np
              test (validation) edges against the held-out test (validation) negatives only
              (src/g_prior.split_negatives: 10% of each TF's unannotated pairs, never
              penalized by --off_scope negatives). Use these to compare fits with and
              without the negative penalty: every candidate was treated alike by every fit.
With --cells_only, TFs without knockdown cells (a fixed at 0, G set by penalties only)
are dropped from every scope.
The split is recomputed from the network, so models without a G prior are scored on
the same test edges; a checkpoint that stored its own split must agree with it.

Rankings: |W| (state_dict['W'] = a_j G_jg, or mean control activity times G for
cell-level activity), |G|, and |z| from <checkpoint>_wald.pt (src/uncertainty.py) when it
exists. Each row reports AUPRC, AUROC and the top-k precision, recall, hits and sign
accuracy; prior_positives counts the scope's positive edges that were in the fit's G prior
(0 means the scope is clean for that fit).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import candidate_masks, edge_metrics
from g_prior import network_pairs, signed_network, split_negatives, split_signed_edges
from regulondb import edge_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("full", "holdout", "validation", "holdout_np", "validation_np")


def _numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _genes_by_tfs(x, shape):
    """Return x as (genes, TFs); some files store (TFs, genes)."""
    x = _numpy(x)
    if x.shape == shape:
        return x
    if x.T.shape == shape:
        return x.T
    raise ValueError(f"matrix of shape {x.shape} does not match {shape}")


def reference(network_csv, gene_names, regulator_names, split_seed, neg_fraction=0.1):
    """Reference edge matrix, candidate masks for every scope, and the split (genes x TFs)."""
    truth = edge_matrix(pd.read_csv(network_csv), gene_names, regulator_names)
    signs = signed_network(network_csv, gene_names, regulator_names)
    prior, validation, test = (m.T.numpy() for m in split_signed_edges(signs, split_seed))
    known = network_pairs(network_csv, gene_names, regulator_names)
    neg_validation, neg_test, _ = (m.T.numpy() for m in split_negatives(known, neg_fraction, split_seed))
    masks = candidate_masks(truth, gene_names, regulator_names, heldout=test)
    masks["validation"] = candidate_masks(truth, gene_names, regulator_names, heldout=validation)["holdout"]
    masks["holdout_np"] = masks["holdout"] & (test | neg_test)
    masks["validation_np"] = masks["validation"] & (validation | neg_validation)
    return truth, masks, {"prior": prior, "validation": validation, "test": test,
                          "neg_validation": neg_validation, "neg_test": neg_test}


def checkpoint_scores(ckpt, wald_path=None):
    """Rankings available for a checkpoint, all (genes, TFs)."""
    W = _numpy(ckpt["state_dict"]["W"]).astype(float)
    scores = {"|W|": W}
    G = ckpt.get("params", {}).get("G") if isinstance(ckpt.get("params"), dict) else None
    G = ckpt.get("G") if G is None else G
    if G is not None:
        scores["|G|"] = _genes_by_tfs(G, W.shape).astype(float)
    if wald_path is not None and Path(wald_path).exists():
        wald = torch.load(wald_path, map_location="cpu", weights_only=False)
        if list(wald["gene_names"]) != list(ckpt["gene_names"]):
            raise ValueError(f"{wald_path}: gene order differs from the checkpoint")
        scores["|z|"] = _genes_by_tfs(wald["z"], W.shape).astype(float)
    return scores


def used_prior(ckpt, shape):
    """Bool (genes, TFs) of edges the fit's G prior saw (all False without a prior)."""
    config = ckpt.get("config", {})
    strength = config.get("prior_fraction", ckpt.get("prior_fraction", 0.0)) or 0.0
    if config.get("g_prior", "none") == "none" and "g_prior" in config:
        strength = 0.0
    if "prior_edges" not in ckpt or strength <= 0:
        return np.zeros(shape, dtype=bool)
    return _genes_by_tfs(ckpt["prior_edges"], shape).astype(bool)


def evaluate_checkpoint(path, network_csv, split_seed=42, top_k=(1000, 5000), scopes=SCOPES,
                        wald_path=None, cache=None, cells_only=False):
    """Metric rows (list of dicts) for one checkpoint."""
    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    genes, regs = list(ckpt["gene_names"]), list(ckpt["regulator_names"])
    key = (tuple(genes), tuple(regs), str(network_csv), split_seed)
    cache = {} if cache is None else cache
    if key not in cache:
        cache[key] = reference(network_csv, genes, regs, split_seed)
    truth, masks, split = cache[key]
    for name in ("test", "validation", "neg_test", "neg_validation"):
        if f"{name}_edges" in ckpt and _genes_by_tfs(ckpt[f"{name}_edges"], truth.shape).any():
            if not np.array_equal(_genes_by_tfs(ckpt[f"{name}_edges"], truth.shape).astype(bool), split[name]):
                raise ValueError(f"{path}: stored {name} edges differ from the split with seed {split_seed}")
    wald_path = wald_path or path.with_name(path.stem + "_wald.pt")
    scores = checkpoint_scores(ckpt, wald_path)
    prior = used_prior(ckpt, truth.shape)
    known = ~np.isnan(truth)
    config = ckpt.get("config", {})
    tf_keep = np.ones(truth.shape[1], dtype=bool)
    if cells_only:
        tf_keep = _numpy(ckpt["params"]["a_mask"]).astype(bool)
    rows = []
    for scope in scopes:
        mask = masks[scope] & tf_keep[None, :]
        for score_name, values in scores.items():
            for k in top_k:
                rows.append({
                    "checkpoint": str(path), "scope": scope, "score": score_name,
                    "activity": config.get("activity", "scalar"), "g_prior": config.get("g_prior"),
                    "margin": config.get("margin"), "prior_fraction": config.get("prior_fraction"),
                    "lam_off": ckpt.get("lam_off", 0.0),
                    "off_fraction": config.get("off_fraction", 0.0), "off_lambda": config.get("off_lambda"),
                    "off_target": config.get("off_target", "G"), "off_norm": config.get("off_norm", "l1"),
                    "off_scope": config.get("off_scope"),
                    "cells_only": cells_only,
                    "prior_positives": int((prior & known & mask).sum()),
                    **edge_metrics(values, mask, truth, top_k=k),
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--network", type=Path, default=PROJECT_ROOT / "data" / "tf_network.csv")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--top_k", type=int, nargs="+", default=[1000, 5000])
    parser.add_argument("--scopes", nargs="+", choices=SCOPES, default=list(SCOPES))
    parser.add_argument("--out", type=Path, default=None, help="CSV with one row per checkpoint, scope, score, k")
    parser.add_argument("--cells_only", action="store_true", help="drop TFs without knockdown cells")
    args = parser.parse_args()
    cache, rows = {}, []
    for path in args.checkpoints:
        rows += evaluate_checkpoint(path, args.network, args.split_seed, args.top_k, args.scopes, cache=cache,
                                    cells_only=args.cells_only)
    df = pd.DataFrame(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
        print(f"wrote {args.out} ({len(df)} rows)")
    show = df[df.top_k == max(args.top_k)].copy()
    show["checkpoint"] = show["checkpoint"].map(lambda p: Path(p).stem)
    cols = ["checkpoint", "scope", "score", "AUPRC", "random_AUPRC", "hits", "precision", "recall",
            "sign_accuracy", "prior_positives"]
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
