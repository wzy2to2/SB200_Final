# Negative penalty (G_prior2)

Exploratory runs from 1 December 2026, on the `G_prior2` branch, in three rounds (penalty on G,
penalty on W = aG, lasso on W + G prior). They test whether penalizing
TF–gene pairs that RegulonDB does not list (the "negative" half of a network prior), or plain
sparsity on G or on W = a G, improves recovery of held-out reference edges. The penalty itself
is an option of `src/train.py` (`--off_*`); this folder only holds the driver, the summary script
and the run outputs. Results and interpretation are in
[`docs/negative_penalty_report.md`](../../docs/negative_penalty_report.md).

## Files

| File | What it does |
|---|---|
| `run.sh` | Fits all 22 settings (scalar TF-only, total-count size factors, 20,000 steps), runs the Wald step for each, scores them with `src/evaluate_edges.py` and calls `summarize.py` and `diagnose.py`. Finished fits are skipped. |
| `summarize.py` | The results table of the report: val (`validation_np`) and test (`holdout_np`) AUPRC for G / aG / z, test hits@1k and @5k, NLL per entry. Writes `summary.csv` and `summary.md`. |
| `diagnose.py` | Per-fit diagnostics: active TFs, sparsity, top-5 concentration (collapse), mass on unpenalized held-out pairs (absorption pool), late oscillation of the penalty, sign accuracy on prior edges. Writes `diagnostics.csv`. |
| `runs/negpen_20261201/` | Checkpoints (`<name>.pt`, `<name>_wald.pt`, git-ignored), training logs (`logs/`), `driver.log`, `edge_metrics.csv` (every fit × scope × score × k), `evaluate.log`, `summary.csv`, `summary.md` and `diagnostics.csv`. |

Run names: `base`, `gprior`, `gprior_neg_F`, `l1_F`, `gprior_negW_L`, `l1W_L`, `gprior_l1W_L`;
the header of `run.sh` explains each. F is `--off_fraction` (λ relative to the initial NLL),
L is `--off_lambda` (absolute λ on the summed-NLL scale).

## Reproduce

    bash experiments/negative_penalty/run.sh          # about 2–5 min per fit on one L40S, plus the Wald step
    python experiments/negative_penalty/summarize.py experiments/negative_penalty/runs/negpen_20261201
    python experiments/negative_penalty/diagnose.py experiments/negative_penalty/runs/negpen_20261201

## Notes

- `driver.log` stops after `gprior_l1W_10`: the driver was stopped while the last fit was
  running. `gprior_l1W_30` finished (see its log) and is included in every table.
- `edge_metrics.csv` was regenerated on 2 December 2026 from the moved checkpoints with the
  current `src/evaluate_edges.py`. It matches the original file exactly on every shared row,
  and adds the `full` scope and the `lam_off` / `off_lambda` / `off_target` / `off_norm` columns.
- The checkpoints and logs still print their original path `results/negpen/`; the folder was
  moved here when the branch was cleaned up.
