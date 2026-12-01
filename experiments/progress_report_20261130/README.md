# Progress report, 30 November 2026

This folder holds one table of every G-prior and activity-design fit and the reference models, scored on the full reference and on the held-out test edges.

**Commands** (run from the repository root; `build.py` takes about 9 minutes on CPU):

    python experiments/progress_report_20261130/build.py    # writes the three CSVs
    python experiments/progress_report_20261130/render.py   # writes report.html (in Chinese)

**Outputs:**
- **`all_metrics.csv`.** Every fit × ranking (|z|, |aG|, |G|, conditional |z|) × scope (full, holdout, validation) × top-k (1,000 and 5,000 for full and holdout; 5,000 for validation).
- **`selected_metrics.csv`.** For each (family, size factor, ranking), the setting with the best validation AUPRC, scored on full and holdout. Fits that used every signed edge in the prior are left out.
- **`reference_metrics.csv`.** The reference models: TF-only (ratio and total), TF-only + global program rank 3, Sigma + TF, LASSO and DESeq2.
- **`report.html`.** The rendered tables.

Some of the checkpoints `build.py` reads were deleted during the 1 December cleanup (see `../README.md`). The CSVs are therefore the permanent record, and `build.py` cannot be rerun in full.

`src/evaluate_edges.py` now computes the same metrics for any checkpoint, and reproduces these numbers on the same files. The English summary of the results is [`docs/activity_prior_report.md`](../../docs/activity_prior_report.md).
