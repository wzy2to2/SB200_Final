"""Per-fit diagnostics of the negative-penalty runs: sparsity, collapse, absorption, prior edges.

Usage (from the repo root):
    python experiments/negative_penalty/diagnose.py experiments/negative_penalty/runs/negpen_20261201

Writes <run_dir>/diagnostics.csv and prints it. Per TF j the row shares below use W_j = a_j G_j;
since a_j is a scalar, shares of W_j^2 equal shares of G_j^2.

Columns
    TFs a>1             TFs whose scale a_j stays above 1 (of 186; all 186 have knockdown cells)
    frac |W|<1e-3       share of all TF-gene pairs with |W| below 1e-3 ("zero")
    nonzero/TF          median over TFs of the number of genes with |W| >= 1e-3
    top5 share          median over TFs of the share of sum_g W_jg^2 on the 5 largest genes
    unpen share         median over TFs of the share of sum_g W_jg^2 on pairs that no
                        negatives penalty touches in the evaluation (held-out edges + held-out
                        negatives, 20% of the unannotated pairs): the "absorption pool"
    mean |W| heldN/penN mean |W| on held-out negatives / on penalized negatives
    osc                 relative SD of the penalty over the last 10 logged points (late oscillation)
    prior W=0           share of the 2,025 prior edges with |W| < 1e-3
    prior sign acc      sign agreement with RegulonDB on non-zero prior edges
    mean |W| prior/other
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from g_prior import prior_edges  # noqa: E402

ZERO = 1e-3


def diagnose(ckpt, e):
    a = ckpt["params"]["a"].numpy()
    G = ckpt["params"]["G"].numpy()
    W = a[:, None] * G  # TFs x genes
    absW, W2 = np.abs(W), W ** 2
    tot = W2.sum(1) + 1e-30
    nz = absW >= ZERO
    held_n = (e["neg_validation"] | e["neg_test"]).numpy()
    unpen = held_n | (e["validation"] | e["test"]).numpy()
    off, prior, signs = e["off"].numpy(), e["prior"].numpy(), e["signs"].numpy()
    offs = [r["off_G"] for r in ckpt["history"] if "off_G" in r]
    osc = float(np.std(offs[-10:]) / np.mean(offs[-10:])) if len(offs) >= 10 else np.nan
    pnz = prior & nz
    return {
        "NLL/entry": ckpt["history"][-1]["nll_per_entry"],
        "steps": ckpt["history"][-1]["step"],
        "lam_off": ckpt.get("lam_off", 0.0),
        "TFs a>1": int((a > 1).sum()),
        "median a": float(np.median(a)),
        "frac |W|<1e-3": float(1 - nz.mean()),
        "nonzero/TF": float(np.median(nz.sum(1))),
        "top5 share": float(np.median(np.sort(W2, 1)[:, ::-1][:, :5].sum(1) / tot)),
        "unpen share": float(np.median((W2 * unpen).sum(1) / tot)),
        "mean |W| heldN": float(absW[held_n].mean()),
        "mean |W| penN": float(absW[off].mean()),
        "osc": osc,
        "prior W=0": float(1 - nz[prior].mean()),
        "prior sign acc": float((np.sign(W[pnz]) == signs[pnz]).mean()),
        "mean |W| prior": float(absW[prior].mean()),
        "mean |W| other": float(absW[~prior].mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--network", type=Path, default=ROOT / "data" / "tf_network.csv")
    args = parser.parse_args()
    rows, e = [], None
    for path in sorted(args.run_dir.glob("*.pt")):
        if path.stem.endswith("_wald"):
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if e is None:  # the split depends only on the network, gene / TF order and seed 42
            e = prior_edges(args.network, ckpt["gene_names"], ckpt["regulator_names"], "split")
        rows.append({"fit": path.stem, **diagnose(ckpt, e)})
    df = pd.DataFrame(rows)
    df.to_csv(args.run_dir / "diagnostics.csv", index=False, float_format="%.6g")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"wrote {args.run_dir / 'diagnostics.csv'}")


if __name__ == "__main__":
    main()
