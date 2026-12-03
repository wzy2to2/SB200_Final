"""Results table of the negative-penalty runs, in the format used in the report.

Usage (from the repo root):
    python experiments/negative_penalty/summarize.py experiments/negative_penalty/runs/negpen_20261201

Reads <run_dir>/edge_metrics.csv (src/evaluate_edges.py) and the checkpoints, and writes
<run_dir>/summary.csv and <run_dir>/summary.md with one row per fit:

    val  = validation_np (682 validation edges vs 72,838 validation negatives), used to choose lambda
    test = holdout_np    (680 test edges vs 72,838 test negatives)
    G = |G_jg|,  aG = |a_j G_jg| (state_dict['W']),  z = Wald |a_j G_jg| / SE_jg

Neither scope's positives nor negatives were penalized by any fit, so every fit is compared fairly.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

ORDER = (["base", "gprior"]
         + [f"gprior_neg_{f}" for f in ("1e-3", "1e-2", "1e-1", "1")]
         + [f"l1_{f}" for f in ("1e-3", "1e-2", "1e-1", "1")]
         + [f"gprior_negW_{l}" for l in (3, 10, 30, 100)]
         + [f"l1W_{l}" for l in (3, 10, 30, 100)]
         + [f"gprior_l1W_{l}" for l in (3, 5, 10, 30)])
SCORE = {"G": "|G|", "aG": "|W|", "z": "|z|"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    m = pd.read_csv(args.run_dir / "edge_metrics.csv")
    m["fit"] = m["checkpoint"].map(lambda c: Path(c).stem)
    m = m.set_index(["fit", "scope", "score", "top_k"])

    def get(fit, scope, score, k, col):
        return m.loc[(fit, scope, SCORE[score], k), col]

    fits = [f for f in ORDER if (args.run_dir / f"{f}.pt").exists()]
    fits += sorted({f for f in m.index.get_level_values("fit")} - set(fits))
    rows = []
    for f in fits:
        ckpt = torch.load(args.run_dir / f"{f}.pt", map_location="cpu", weights_only=False)
        rows.append({
            "fit": f,
            "val AUPRC aG": get(f, "validation_np", "aG", 1000, "AUPRC"),
            "val AUPRC z": get(f, "validation_np", "z", 1000, "AUPRC"),
            "test AUPRC G": get(f, "holdout_np", "G", 1000, "AUPRC"),
            "test AUPRC aG": get(f, "holdout_np", "aG", 1000, "AUPRC"),
            "test AUPRC z": get(f, "holdout_np", "z", 1000, "AUPRC"),
            "test hits@1k aG": int(get(f, "holdout_np", "aG", 1000, "hits")),
            "test hits@1k z": int(get(f, "holdout_np", "z", 1000, "hits")),
            "test hits@5k aG": int(get(f, "holdout_np", "aG", 5000, "hits")),
            "test hits@5k z": int(get(f, "holdout_np", "z", 5000, "hits")),
            "NLL/entry": ckpt["history"][-1]["nll_per_entry"],
            "lam_off": ckpt.get("lam_off", 0.0),
        })
    df = pd.DataFrame(rows)
    df.to_csv(args.run_dir / "summary.csv", index=False, float_format="%.6g")

    head = ["fit", "val AUPRC aG", "val AUPRC z", "test AUPRC G", "test AUPRC aG", "test AUPRC z",
            "test hits@1k aG / z", "test hits@5k aG / z", "NLL/entry"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for d in df.to_dict("records"):
        lines.append("| " + " | ".join([
            d["fit"], *(f"{d[c]:.4f}" for c in head[1:6]),
            f"{d['test hits@1k aG']} / {d['test hits@1k z']}",
            f"{d['test hits@5k aG']} / {d['test hits@5k z']}",
            f"{d['NLL/entry']:.4f}"]) + " |")
    (args.run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {args.run_dir / 'summary.csv'} and summary.md")


if __name__ == "__main__":
    main()
