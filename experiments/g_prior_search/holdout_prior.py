"""Choose G-prior hyperparameters on withheld RegulonDB edges and report the test edges.

For every (margin, prior_fraction) of the grid, fits
    src/train.py --g_prior split --split_seed S --margin m --prior_fraction f <train args>
(the prior sees only the prior part of each TF's signed edges, src/g_prior.py), runs
src/uncertainty.py for |z| (scalar Wald, or conditional Wald for cell-level activity),
scores every fit on the validation edges, picks the best validation AUPRC, and reports
that fit on the held-out test edges and on the full reference. prior_fraction 0 is the
same model without a prior. Arguments after "--" go to train.py unchanged.

Run from the repo root, e.g.
    python experiments/g_prior_search/holdout_prior.py --run_dir experiments/g_prior_search/runs/scalar_total --gpus 0 1 \
        -- --model tf_only --size_factor total --steps2 20000
    python experiments/g_prior_search/holdout_prior.py --run_dir experiments/g_prior_search/runs/baseline_ap1_total --gpus 0 1 \
        -- --model tf_only --size_factor total --activity baseline --activity_penalty 1 --steps2 10000

Writes in run_dir: one checkpoint, Wald file and log per grid point (finished points are
reused on rerun), metrics.csv (every fit, scope, ranking and k) and summary.json
(validation table, selected setting, its test and full metrics). --refit_all also fits the
selected setting with every signed edge in the prior (--g_prior all); that fit's holdout
numbers are not held out (prior_positives > 0).
"""

import argparse
import json
import os
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC))
from evaluate_edges import evaluate_checkpoint  # noqa: E402
MARGINS = (0.0, 0.005, 0.02, 0.05)
FRACTIONS = (1e-6, 1e-4, 1e-2)
RESERVED = ("--g_prior", "--margin", "--prior_fraction", "--split_seed", "--out")


def grid(margins, fractions, with_baseline=True):
    points = [(0.0, 0.0)] if with_baseline else []
    return points + [(m, f) for m in margins for f in fractions if (m, f) not in points]


def run_point(name, train_args, run_dir, wald, gpus, extra):
    """Fit one grid point and its Wald scores unless both already exist."""
    out = run_dir / f"{name}.pt"
    wald_out = run_dir / f"{name}_wald.pt"
    if out.exists() and (wald_out.exists() or not wald):
        return out
    gpu = gpus.get() if gpus is not None else None
    env = dict(os.environ)
    device = []
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        device = ["--device", "cuda"]
    try:
        with open(run_dir / f"{name}.log", "a") as log:
            if not out.exists():
                cmd = [sys.executable, str(SRC / "train.py"), *train_args, "--out", str(out), *device, *extra]
                log.write(" ".join(cmd) + "\n"); log.flush()
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True, cwd=PROJECT_ROOT)
            if wald:
                cmd = [sys.executable, str(SRC / "uncertainty.py"), str(out), "--out", str(wald_out), *device]
                log.write(" ".join(cmd) + "\n"); log.flush()
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, check=True, cwd=PROJECT_ROOT)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{name} failed; see {run_dir / (name + '.log')}") from error
    finally:
        if gpu is not None:
            gpus.put(gpu)
    print(f"done {name}", flush=True)
    return out


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    own, extra = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--margins", type=float, nargs="+", default=list(MARGINS))
    parser.add_argument("--fractions", type=float, nargs="+", default=list(FRACTIONS))
    parser.add_argument("--no_baseline", action="store_true", help="leave out the no-prior point (fraction 0)")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--network", type=Path, default=PROJECT_ROOT / "data" / "tf_network.csv")
    parser.add_argument("--select_score", choices=["|z|", "|W|", "|G|"], default="|z|",
                        help="ranking whose validation AUPRC picks the setting")
    parser.add_argument("--no_wald", action="store_true", help="skip uncertainty.py (|z| unavailable)")
    parser.add_argument("--refit_all", action="store_true",
                        help="also fit the selected setting with every signed edge in the prior")
    parser.add_argument("--gpus", nargs="+", default=None,
                        help="GPU ids; grid points run in parallel, one per GPU (default: one at a time)")
    args = parser.parse_args(own)
    if any(a.split("=")[0] in RESERVED for a in extra):
        parser.error(f"{', '.join(RESERVED)} are set by this script; do not pass them to train.py")
    if args.no_wald and args.select_score == "|z|":
        parser.error("--no_wald needs --select_score |W| or |G|")
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    gpus = None
    if args.gpus:
        gpus = queue.Queue()
        for g in args.gpus:
            gpus.put(g)
    common = ["--network", str(args.network), "--split_seed", str(args.split_seed)]

    points = grid(args.margins, args.fractions, not args.no_baseline)
    names = {p: f"split_m{p[0]:.3f}_f{p[1]:.0e}" for p in points}
    with ThreadPoolExecutor(max_workers=len(args.gpus) if args.gpus else 1) as pool:
        futures = {p: pool.submit(run_point, names[p],
                                  ["--g_prior", "split", "--margin", str(p[0]), "--prior_fraction", str(p[1]),
                                   *common], run_dir, not args.no_wald, gpus, extra)
                   for p in points}
        checkpoints = {p: f.result() for p, f in futures.items()}

    cache, rows = {}, []
    for p, path in checkpoints.items():
        rows += evaluate_checkpoint(path, args.network, args.split_seed, cache=cache)
    df = pd.DataFrame(rows)
    validation = df[(df.scope == "validation") & (df.score == args.select_score) & (df.top_k == 5000)]
    validation = validation.set_index("checkpoint")
    best_path = validation["AUPRC"].idxmax()
    best = next(p for p, c in checkpoints.items() if str(c) == best_path)
    print(f"selected margin {best[0]}, prior_fraction {best[1]} "
          f"(validation AUPRC {validation.loc[best_path, 'AUPRC']:.4f} by {args.select_score})", flush=True)

    summary = {
        "train_args": extra, "split_seed": args.split_seed, "select_score": args.select_score,
        "validation": [{"margin": p[0], "prior_fraction": p[1], "checkpoint": str(c),
                        "AUPRC": float(validation.loc[str(c), "AUPRC"])} for p, c in checkpoints.items()],
        "selected": {"margin": best[0], "prior_fraction": best[1], "checkpoint": best_path},
        "selected_metrics": df[(df.checkpoint == best_path) & (df.scope != "validation")].to_dict("records"),
        "no_prior_metrics": (df[(df.checkpoint == str(checkpoints[(0.0, 0.0)])) & (df.scope != "validation")]
                             .to_dict("records") if (0.0, 0.0) in checkpoints else None),
    }
    if args.refit_all:
        name = f"all_m{best[0]:.3f}_f{best[1]:.0e}"
        path = run_point(name, ["--g_prior", "all", "--margin", str(best[0]), "--prior_fraction", str(best[1]),
                                *common], run_dir, not args.no_wald, gpus, extra)
        refit = evaluate_checkpoint(path, args.network, args.split_seed, cache=cache)
        df = pd.concat([df, pd.DataFrame(refit)], ignore_index=True)
        summary["all_prior"] = {"checkpoint": str(path), "metrics": [r for r in refit if r["scope"] == "full"]}
    df.to_csv(run_dir / "metrics.csv", index=False)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    show = df[(df.top_k == 5000) & (df.score == args.select_score) & (df.scope != "validation")].copy()
    show = show[show.checkpoint.isin([best_path, str(checkpoints.get((0.0, 0.0), ""))])]
    show["checkpoint"] = show["checkpoint"].map(lambda c: Path(c).stem)
    print(show[["checkpoint", "scope", "AUPRC", "hits", "precision", "recall", "sign_accuracy",
                "prior_positives"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"wrote {run_dir / 'metrics.csv'} and {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
