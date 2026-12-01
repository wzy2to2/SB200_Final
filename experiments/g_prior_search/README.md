# G-prior hyperparameter search on withheld edges

`holdout_prior.py` searches the G-prior hyperparameters for any `src/train.py` configuration. It was moved here from `src/` on 1 December 2026, so that `src/` holds only the model code and `results/` holds only final fits.

For each (margin, prior_fraction) in the grid, the script:
1. fits `src/train.py --g_prior split` (the prior sees only the 2,025 prior edges);
2. runs `src/uncertainty.py`;
3. scores the fit on the 682 validation edges.

It then picks the best validation AUPRC and reports that fit on the 680 test edges and on the full reference. The default grid is margins 0, 0.005, 0.02, 0.05 × fractions 1e-6, 1e-4, 1e-2, plus no prior: 13 fits. `--refit_all` adds one fit of the selected setting with every signed edge in the prior.

    python experiments/g_prior_search/holdout_prior.py --run_dir experiments/g_prior_search/runs/scalar_total --gpus 0 1 \
        -- --model tf_only --size_factor total --steps2 20000

Arguments after `--` go to `src/train.py` unchanged. Points already finished in `run_dir` are reused.

**Outputs.** The script writes one checkpoint, Wald file and log per grid point, plus `metrics.csv` and `summary.json`. Checkpoints are not tracked by Git.

**Status.** No full search has been run with this script yet. The searches behind the settings in `results/` were run with the earlier experiment code:
- `../tf_only_g_prior/` for the scalar model;
- `../activity_matrix/` for free and kd_zero A, with ratio size factors;
- `../total_count_retraining/` for the total-count repeats of those;
- `../activity_baseline/` for A = a + δ.

The selected settings are summarized in [`docs/activity_prior_report.md`](../../docs/activity_prior_report.md).
