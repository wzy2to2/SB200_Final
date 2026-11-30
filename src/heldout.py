"""Held-out prediction of knockdown colonies, scored per TF as a gain over a null model.

For each held-out colony, the log-likelihood of its counts (summed over genes) under
a fitted model minus that under the null model (gene baselines and strain offsets,
no TF effects) fitted on the same training colonies. Summing over genes, instead of
averaging over all entries, keeps the score on the scale where models differ: a
TF's real effects earn likelihood, and effects fitted to noise cost about 1/2 nat
per gene. Both models must come from `train.py --holdout` with the same split.

Optionally the model's own TF effects are replaced by shrunk ones
(`src/shrinkage.py`), so raw and shrunk effects are scored on the same colonies.

Run from the repo root:
    python src/heldout.py results/holdout/grn_tf_only_guide_ho.pt \\
        --null results/holdout/grn_null_guide_ho.pt --eb results/holdout/grn_tf_only_guide_ho_eb.pt \\
        --out results/holdout/heldout_gain_guide.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import GRNData
from model import nb_log_prob
from uncertainty import model_from_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def colony_loglik(model, data, cells, effect=None):
    """Per-colony log-likelihood summed over kept genes. `effect` (genes x TFs, the
    a_j G_jg convention of state_dict['W']) replaces the model's TF effects."""
    x, log_s, keep, pert, strain = data.batch(cells)
    log_mu = model.log_mu(cells, log_s, pert, strain)
    if effect is not None:
        own = model.export_W().to(log_mu.dtype)                          # genes x TFs
        new = torch.as_tensor(effect, device=log_mu.device, dtype=log_mu.dtype)
        j = pert.clamp(min=0)
        kd = model.kd_weight(cells, pert).to(log_mu.dtype).unsqueeze(1)
        log_mu = log_mu + kd * (own[:, j].T - new[:, j].T)
    return (nb_log_prob(x, log_mu, model.log_theta.unsqueeze(0)) * keep).sum(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--null", type=Path, required=True)
    parser.add_argument("--eb", type=Path, default=None, help="shrunk effects from src/shrinkage.py")
    parser.add_argument("--adata", type=Path, default=PROJECT_ROOT / "data" / "adata_filt.h5ad")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    import anndata as ad
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    nk = torch.load(args.null, map_location="cpu", weights_only=False)
    assert np.array_equal(ck["test_cells"], nk["test_cells"]) and len(ck["test_cells"]), "models need the same held-out colonies"
    for key in ("size_factor", "depth_slope"):
        assert ck["config"].get(key) == nk["config"].get(key), f"models differ in {key}"
    regulators = (PROJECT_ROOT / "data" / "tf_list.txt").read_text().split()
    data = GRNData.from_anndata(ad.read_h5ad(args.adata), regulators,
                                size_factor=ck["config"].get("size_factor", "ratio")).to(args.device)
    cells = torch.as_tensor(ck["test_cells"], device=args.device)
    model, null = model_from_checkpoint(ck, args.device), model_from_checkpoint(nk, args.device)
    base = colony_loglik(null, data, cells)
    gains = {"raw": colony_loglik(model, data, cells) - base}
    if args.eb:
        eb = torch.load(args.eb, weights_only=False)
        assert list(eb["gene_names"]) == list(ck["gene_names"])
        gains["shrunk"] = colony_loglik(model, data, cells, eb["post_mean"]) - base
    pert = data.pert[cells].cpu().numpy()
    n_entries = float(data.batch(cells)[2].sum())
    rows = []
    for j, name in enumerate(data.regulator_names):
        m = pert == j
        if m.any():
            rows.append({"tf": name, "n_test_colonies": int(m.sum()),
                         **{f"gain_{k}": float(v.cpu().numpy()[m].mean()) for k, v in gains.items()}})
    table = pd.DataFrame(rows)
    ctrl = pert < 0
    print(f"{len(cells)} held-out colonies ({ctrl.sum()} controls) covering {len(table)} TFs")
    print(f"null held-out NLL per entry {-float(base.sum()) / n_entries:.5f}")
    for k, v in gains.items():
        col = table[f"gain_{k}"]
        print(f"{k:7s} effects: NLL per entry {-(float(base.sum()) + float(v.sum())) / n_entries:.5f}; "
              f"gain per held-out colony, median over TFs {col.median():+.1f} nats; "
              f"TFs better than null {(col > 0).sum()} of {len(col)}; controls {float(v.cpu().numpy()[ctrl].sum()):+.0f} nats total")
    if args.out:
        table.to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
