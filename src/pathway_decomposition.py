"""Decompose TF knockdown responses into known pathway signatures plus a remainder.

For a TF j with a broad knockdown response, its effects delta_jg (TF-only fit) are
modeled across genes g as

    delta_jg  ~  sum_k c_jk S_kg  +  D_jg,

where S_k is the measured knockdown signature of a pre-specified intermediate k
(another perturbation in the screen, fitted against the same control colonies;
shrunk effects from src/shrinkage.py are used to reduce noise), c_jk says how
strongly knockdown of j engages pathway k, and D_jg is the remainder, the candidate
direct part. c_j is fitted by a lasso weighted by 1/se^2, cross-fitted over two
random halves of the genes: the remainder of a gene always comes from coefficients
fitted on the other half, and the lasso penalty is chosen by held-out fit.

Reported per TF:
- held-out explained share: 1 - sum w (delta - fit)^2 / sum w delta^2 over all genes
  (cross-fitted), the share expected from noise alone (the ceiling), and a null with
  the gene labels of the signatures permuted;
- the selected pathways and coefficients (fit on all genes);
- per-TF average precision of the TF's RegulonDB targets when its genes are ranked
  by |z| = |delta| / se and by the remainder |D| / se.

Run from the repo root:
    python src/pathway_decomposition.py results/grn_tf_only.pt results/pathway_pilot/grn_intermediates.pt \\
        --tfs racr iscr pdhr hns crp ihfa fis fur argr arca lrp --out results/pathway_pilot/decomposition.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Lasso
from sklearn.metrics import average_precision_score

from regulondb import edge_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load(path, key):
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d, pd.DataFrame(np.asarray(d[key], dtype=np.float64), index=d["gene_names"], columns=d["regulator_names"])


def _fit(X, y, w, alpha):
    """Weighted lasso on standardized columns; returns coefficients on the original scale."""
    sw = w / w.mean()
    scale = np.sqrt(np.average(X ** 2, axis=0, weights=sw)).clip(min=1e-12)
    model = Lasso(alpha=alpha, fit_intercept=False, max_iter=20000, tol=1e-6)
    model.fit(X / scale, y, sample_weight=sw)
    return model.coef_ / scale


def _share(y, fit, w):
    return 1 - np.sum(w * (y - fit) ** 2) / np.sum(w * y ** 2)


def cross_fit(X, y, w, alphas, seed=0):
    """Choose alpha by two-fold held-out fit over genes; return cross-fitted predictions and alpha."""
    rng = np.random.default_rng(seed)
    half = rng.random(len(y)) < 0.5
    best = None
    for alpha in alphas:
        pred = np.empty_like(y)
        for train in (half, ~half):
            pred[~train] = X[~train] @ _fit(X[train], y[train], w[train], alpha)
        score = _share(y, pred, w)
        if best is None or score > best[0]:
            best = (score, alpha, pred)
    return best[2], best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tf_checkpoint", type=Path, help="TF-only fit of the broad responders (with *_wald.pt)")
    parser.add_argument("signature_checkpoint", type=Path, help="TF-only fit of the intermediates (with *_eb.pt)")
    parser.add_argument("--tfs", nargs="+", required=True)
    parser.add_argument("--network", type=Path, default=PROJECT_ROOT / "data" / "tf_network.csv")
    parser.add_argument("--permutations", type=int, default=20)
    parser.add_argument("--min_nonzero", type=float, default=1e-3,
                        help="drop signatures whose shrinkage prior gives fewer responding genes than this share")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random split of genes into two halves")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    ck = torch.load(args.tf_checkpoint, map_location="cpu", weights_only=False)
    genes, regs = list(ck["gene_names"]), list(ck["regulator_names"])
    delta = pd.DataFrame(ck["state_dict"]["W"].numpy().astype(np.float64), index=genes, columns=regs)
    _, se = _load(args.tf_checkpoint.with_name(args.tf_checkpoint.stem + "_wald.pt"), "se")
    eb, sig = _load(args.signature_checkpoint.with_name(args.signature_checkpoint.stem + "_eb.pt"), "post_mean")
    sig = sig.loc[genes]
    nonzero = 1 - np.asarray(eb["pi"])[:, 0]
    dropped = [k for k, v in zip(sig.columns, nonzero) if v < args.min_nonzero]
    sig = sig.drop(columns=dropped)
    print(f"signatures used: {sig.shape[1]}; dropped (knockdown changes almost nothing): {', '.join(dropped) or 'none'}")
    truth = edge_matrix(pd.read_csv(args.network), genes, regs)
    alphas = np.logspace(-4, -0.5, 15)

    rows, coef_rows = [], []
    for tf in args.tfs:
        j = regs.index(tf)
        cols = [k for k in sig.columns if k != tf]
        X_all = sig[cols].to_numpy()
        s = se[tf].to_numpy()
        ok = np.isfinite(s) & (s > 0) & np.isfinite(X_all).all(axis=1) & (np.array(genes) != tf)
        y, w, X = delta[tf].to_numpy()[ok], 1 / s[ok] ** 2, X_all[ok]
        pred, alpha = cross_fit(X, y, w, alphas, seed=args.seed)
        explained = _share(y, pred, w)
        ceiling = 1 - len(y) / np.sum(w * y ** 2)                     # share not attributable to noise
        rng = np.random.default_rng(1)
        null = [_share(y, cross_fit(X[rng.permutation(len(y))], y, w, alphas[::3], seed=p)[0], w)
                for p in range(args.permutations)]
        coef = _fit(X, y, w, alpha)
        for k, c in zip(cols, coef):
            if c != 0:
                coef_rows.append({"tf": tf, "pathway": k, "coefficient": c,
                                  "contribution": float(np.sqrt(np.average((c * X[:, cols.index(k)]) ** 2, weights=w)))})
        z = y / s[ok]
        z_rem = (y - pred) / s[ok]
        known = np.isfinite(truth[ok, j])
        row = {"tf": tf, "genes": int(ok.sum()), "known_targets": int(known.sum()),
               "explained_heldout": explained, "explainable_ceiling": ceiling,
               "null_mean": float(np.mean(null)), "null_max": float(np.max(null)),
               "pathways_selected": int((coef != 0).sum()),
               "responding_before": int((np.abs(z) > 3).sum()), "responding_after": int((np.abs(z_rem) > 3).sum())}
        if known.any():
            row["ap_z"] = average_precision_score(known, np.abs(z))
            row["ap_remainder"] = average_precision_score(known, np.abs(z_rem))
            row["random_ap"] = known.mean()
            strong = known & (np.abs(z) > 3)
            row["known_responding_kept"] = f"{int((strong & (np.abs(z_rem) > 3)).sum())} of {int(strong.sum())}"
        rows.append(row)

    table = pd.DataFrame(rows).set_index("tf")
    coefs = pd.DataFrame(coef_rows)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string())
    for tf in args.tfs:
        c = coefs[coefs.tf == tf].sort_values("contribution", ascending=False).head(5) if len(coefs) else coefs
        print(f"{tf}: " + ", ".join(f"{r.pathway} {r.coefficient:+.2f}" for r in c.itertuples()) if len(c) else f"{tf}: none")
    if args.out:
        table.to_csv(args.out)
        coefs.to_csv(args.out.with_name(args.out.stem + "_coefficients.csv"), index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
