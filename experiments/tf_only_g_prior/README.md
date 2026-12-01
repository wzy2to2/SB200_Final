# Scalar-activity TF-only model with a directional G prior

> **Status (1 Dec 2026): finished; superseded by `src/`.** The same model is now
> `python src/train.py --model tf_only --g_prior split --margin M --prior_fraction F`, and the grid search is
> `python src/holdout_prior.py --run_dir DIR -- --model tf_only --steps2 20000`.
> Kept for its results: `runs/scalar_prior_20261129/` (ratio size factors, 13 grid fits plus the all-prior refit).
> Validation selected m = 0, f = 0.01, which scores 0.0155 on held-out edges against 0.0151 without a prior,
> so the prior gives no real gain. The smoke-check runs were deleted.
> Summary: [`docs/activity_prior_report.md`](../../docs/activity_prior_report.md).

This experiment subclasses the existing `src/model.py` GRN and calls the original `src/train.py` fitting loop. The scalar `a` and knockdown design, `G` row normalization, baseline, strain offset, ratio size factors, control-derived dispersion, optimizer, and likelihood are inherited from the source model. A signed-edge penalty replaces the unused sigma prior in the experimental subclass only:

```
L_G = sum_(known signed edges) max(0, margin - sign * G)^2
loss = negative_binomial_NLL + lambda_G * L_G
```

Dual and unannotated edges do not enter this penalty. For a specified fraction, `lambda_G` scales the initial penalty to that fraction of the initial NLL, and is saved for each fit. Margins are 0, 0.005, 0.02 and 0.05; fractions are 1e-6, 1e-4 and 1e-2, plus a zero-prior baseline. Each fit starts from the same seed and runs for up to 20,000 steps using the original projected optimizer and stopping rule.

```bash
python experiments/tf_only_g_prior/check.py
python experiments/tf_only_g_prior/sweep.py --run-dir experiments/tf_only_g_prior/runs/example --steps 20000
```

The network split is stratified per TF with seed 42: 2,025 prior edges, 682 validation edges, and 680 test edges. Validation selects a candidate by AUPRC of absolute Wald z; the selected candidate is scored on test edges and then trained using all known signed edges. Outputs include trained checkpoints, per-edge Wald SE and z, split masks, observed cell IDs, and a `summary.json`. Network and AnnData SHA256 hashes are recorded. Original data and results are not overwritten.

Evaluation excludes prior and other known edges from the candidate set, as well as dual, self and excluded-gene edges. Remaining unannotated pairs are treated as negatives for this proxy evaluation, although the reference is incomplete. Top-5,000 sign accuracy is calculated only among known held-out edges in the selected predictions. This same test split was inspected in earlier experiments, so test scores are exploratory and not independent final confirmation. All cells are used in fitting.

Wald SE uses the original likelihood Fisher information for `a_j * G_jg`, conditioning on fitted size factors and dispersion. The prior and row-norm constraint are ignored in that information calculation. Consequently z is an approximate ranking score and no calibrated p-value or FDR is claimed.

To resume an interrupted run, first ensure its previous process has stopped, then use the same arguments with `--resume`. Completed checkpoint and Wald pairs are reused; input hashes and settings must match. Incomplete or corrupt outputs are not overwritten and need manual inspection.
