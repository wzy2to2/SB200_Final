"""Split-half reproducibility of TF effects across independent guides (no RegulonDB).

Two TF-only fits on complementary halves of the guides (`train.py --holdout 0.5
--holdout_by guide`, once plain and once with `--holdout_complement`; control guides
are split too). For each TF, the two halves' scores over genes are compared:

- Spearman correlation of the scores across genes;
- top-k overlap: share of half A's k highest-|score| genes that are also in half B's top k;
- replication: share of half A's top k with the same sign and |z| > 2 in half B.

Run from the repo root:
    python src/reproducibility.py results/holdout/grn_tf_only_halfA.pt results/holdout/grn_tf_only_halfB.pt
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


def scores(ckpt_path):
    """Score matrices (genes x TFs) of one fit: raw effect, Wald z and, if present, shrunk effect."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wald = torch.load(ckpt_path.with_name(ckpt_path.stem + "_wald.pt"), weights_only=False)
    out = {"|log FC|": ck["state_dict"]["W"].numpy().astype(np.float64),
           "|Wald z|": np.nan_to_num(wald["z"].astype(np.float64))}
    eb_path = ckpt_path.with_name(ckpt_path.stem + "_eb.pt")
    if eb_path.exists():
        out["|shrunk effect|"] = torch.load(eb_path, weights_only=False)["post_mean"].astype(np.float64)
    tested = np.isfinite(wald["se"])
    return out, tested, np.nan_to_num(wald["z"].astype(np.float64)), list(ck["regulator_names"])


def per_tf(a, b, za, zb, tested, k=50):
    rows = []
    for j in range(a.shape[1]):
        m = tested[:, j]
        if m.sum() < k:
            rows.append((np.nan, np.nan, np.nan))
            continue
        x, y = a[m, j], b[m, j]
        top_a = np.argsort(-np.abs(x))[:k]
        top_b = set(np.argsort(-np.abs(y))[:k])
        rho = spearmanr(x, y)[0]
        overlap = np.mean([g in top_b for g in top_a])
        rep = np.mean((np.sign(za[m, j][top_a]) == np.sign(zb[m, j][top_a])) & (np.abs(zb[m, j][top_a]) > 2))
        rows.append((rho, overlap, rep))
    return np.array(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("half_a", type=Path)
    parser.add_argument("half_b", type=Path)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--responsive", type=Path, default=Path("results/grn_tf_only_wald.pt"),
                        help="Wald file of the full fit, to label TFs with >= 5 significant targets")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    sa, ta, za, regs = scores(args.half_a)
    sb, tb, zb, regs_b = scores(args.half_b)
    assert regs == regs_b
    tested = ta & tb
    full = torch.load(args.responsive, weights_only=False)
    responsive = (np.nan_to_num(full["padj"], nan=1) < 0.05).sum(0) >= 5
    rows = []
    for name in sa:
        r = per_tf(sa[name], sb[name], za, zb, tested, args.k)
        for lab, sel in [("responsive", responsive), ("unresponsive", ~responsive)]:
            v = r[sel]
            rows.append({"score": name, "TFs": lab, "n": int(np.isfinite(v[:, 0]).sum()),
                         "median Spearman": np.nanmedian(v[:, 0]), f"median top-{args.k} overlap": np.nanmedian(v[:, 1]),
                         f"median replication of top {args.k}": np.nanmedian(v[:, 2])})
        if name == "|Wald z|":
            detail = pd.DataFrame(r, columns=["spearman", f"top{args.k}_overlap", f"replication_top{args.k}"], index=regs)
            detail["responsive"] = responsive
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    # global ranking across TFs: overlap of the two halves' top-K pairs
    for name, scale in [("|Wald z|", False), ("z / ||z_j||", True)]:
        a, b = za.copy(), zb.copy()
        a[~tested], b[~tested] = 0, 0
        if scale:
            a = a / np.linalg.norm(a, axis=0, keepdims=True).clip(min=1e-12)
            b = b / np.linalg.norm(b, axis=0, keepdims=True).clip(min=1e-12)
        for K in (500, 5000):
            top_a = set(np.argsort(-np.abs(a).ravel())[:K]); top_b = set(np.argsort(-np.abs(b).ravel())[:K])
            print(f"global top {K} pairs shared by both halves, {name}: {len(top_a & top_b) / K:.1%}")
    if args.out:
        detail.to_csv(args.out)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
