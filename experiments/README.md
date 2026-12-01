# Experiments index

These are exploratory experiments run between 29 November and 1 December 2026. Each folder is self-contained and leaves `src/` and `results/` unchanged.

The models that worked out are now options in `src/`. Results and run commands are summarized in [`docs/activity_prior_report.md`](../docs/activity_prior_report.md). The folders here are kept for their run outputs and to show how those numbers were produced.

All edge evaluations use the seed-42 per-TF split of signed RegulonDB edges: 2,025 prior, 682 validation and 680 test edges. That split was inspected during development, so the held-out numbers are exploratory.

## Folders, in the order they were run

| Folder | What it tested | Status | `src/` equivalent | Main outputs |
|---|---|---|---|---|
| [`activity_matrix/`](activity_matrix/) | Cell-level activity matrix A (`free`, `kd_zero`), TF-only and Sigma + TF, with the signed G prior. Also holds the conditional Wald and the first held-out edge evaluation. Ratio size factors. | Finished, superseded. Two other folders still import its modules. | `train.py --activity free\|kd_zero`, `uncertainty.py`, `evaluate_edges.py` | `runs/edge_holdout_20261129/`, `runs/margin_sweep_20261129/` (pruned, see below) |
| [`tf_only_g_prior/`](tf_only_g_prior/) | Original scalar activity plus the signed G prior: margin × strength grid, validation selection, test scoring. Ratio size factors. | Finished, superseded | `train.py --g_prior split`, `holdout_prior.py` | `runs/scalar_prior_20261129/` (complete) |
| `full_network_comparison.py` → `full_network_comparison_20261129.csv` | Re-scores every model above on all 3,621 reference edges. | Finished, superseded | `evaluate_edges.py` (full scope) | the CSV |
| `eight_model_groundtruth_comparison.py` + `render_grn_report.py` | Eight selected models on the full reference (top 5k) and held-out edges (top 1k), with an audit of edge directions. | Finished | `evaluate_edges.py` | [`eight_model_report_20261129/report.html`](eight_model_report_20261129/report.html) |
| [`total_count_retraining/`](total_count_retraining/) | Repeats the three ratio experiments with total-count size factors, and compares ratio with total. | Finished | `train.py --size_factor total` | `runs/total_20261130/` (`comparison/report.html` compares ratio and total) |
| [`activity_baseline/`](activity_baseline/) | A = a + δ with a Gaussian penalty on δ: a weak-penalty sweep with the G prior, then strong penalties without it. | Finished, superseded | `train.py --activity baseline --activity_penalty L` | `runs/strong_penalty_20261130/` (5 fits, complete), `runs/sweep_local_20261130/` (40 fits, 2 checkpoints kept) |
| [`g_prior_search/`](g_prior_search/) | The G-prior search for any `src/train.py` configuration: grid, validation selection, test report. Moved out of `src/`. | Script only; no full search run yet | uses `src/train.py`, `uncertainty.py`, `evaluate_edges.py` | `runs/<name>/` (when run) |
| [`progress_report_20261130/`](progress_report_20261130/) | Collects all of the above and the reference models into one table, chooses each family's setting on validation edges, and reports full and held-out scores. | Finished | `evaluate_edges.py` | `report.html`, `all_metrics.csv`, `selected_metrics.csv`, `reference_metrics.csv` |

`experiment_inputs.py` is a shared helper. It validates the cached dispersion inputs used by `activity_matrix/`, `tf_only_g_prior/` and `total_count_retraining/`.

## Results at a glance

Held-out test edges, best validation-selected setting per design. Random AUPRC is 0.0009.

| Design | Size factors | Best held-out AUPRC | Ranking |
|---|---|---|---|
| Scalar a, TF-only + global program rank 3 (reference, `results/`) | total | **0.0190** | Wald \|z\| |
| Scalar a + G prior (`tf_only_g_prior`) | ratio | 0.0155 (no prior: 0.0151) | Wald \|z\| |
| Scalar a + G prior (`total_count_retraining`) | total | 0.0140 (selects no prior) | Wald \|z\| |
| a + δ, strong penalty λ = 100 (`activity_baseline`) | total | 0.0122 | conditional \|z\| |
| a + δ, weak penalty ≤ 0.1, + G prior (`activity_baseline`) | total | 0.0017 | \|aG\| |
| Cell A `free` / `kd_zero`, with or without sigma, + G prior (`activity_matrix`, `total_count_retraining`) | both | 0.0009–0.0012 | any |

What the table shows:
- The G prior does not improve held-out edges.
- A free cell-level A is at chance.
- Penalizing A strongly enough to work turns it back into the scalar model.

See the report for the full tables and the reasoning.

## Dependencies between folders

Moving or renaming these files breaks the imports listed here, so keep them where they are:
- `activity_baseline/` imports `activity_matrix/activity_model.py`.
- `tf_only_g_prior/` imports `activity_matrix/activity_model.py` and `experiment_inputs.py`.
- `total_count_retraining/run.py` calls the training scripts of `tf_only_g_prior/` and `activity_matrix/`.
- `progress_report_20261130/build.py` reads the run folders listed above and reuses `total_count_retraining/compare.py:score_metrics`.
- `full_network_comparison.py` reads `activity_matrix/runs/` and `tf_only_g_prior/runs/`.

## What was kept (cleanup, 1 Dec 2026)

Run outputs were pruned to the important results, from about 6.4 GB down to 1.6 GB. Every metric of every deleted fit is preserved in [`progress_report_20261130/all_metrics.csv`](progress_report_20261130/all_metrics.csv). All logs, `summary.json`, `validation.json` and `diagnose.json` files were kept.

**Kept in full:**
- The scalar G-prior grids, with checkpoints and Wald files: `tf_only_g_prior/runs/scalar_prior_20261129/` and `total_count_retraining/runs/total_20261130/scalar_tf_only_g_prior/`.
- `activity_baseline/runs/strong_penalty_20261130/`, all five λ.
- `total_count_retraining/runs/total_20261130/inputs/` and `comparison/`.

**Kept in part, for the cell-level A designs:**
- The 10,000-step final fits on the edge split, with their conditional Wald files: `final_split_*.pt` and `wald_*.pt` in `activity_matrix/runs/edge_holdout_20261129/` and `total_count_retraining/runs/total_20261130/activity_initial/`.
- The validation-selected margin fits in `margin_sweep_20261129/` and `activity_margin_tf_only/`.
- The two validation-selected weak-penalty a + δ fits, `sweep_local_20261130/task_31` and `task_36`.

**Deleted:**
- the 2,000-step screening fits (`sweep_*.pt`);
- the all-prior refits of the cell-level designs (`final_all_*.pt`, `all_*_selected.pt`);
- the margin-grid fits that validation did not select;
- 38 weak-penalty checkpoints;
- the uncentred Wald files that failed;
- the old 500-step prototype fits on the outdated data;
- the smoke and check runs;
- the superseded `eight_model_comparison_20261129/` folder;
- all `__pycache__` folders.

**Effect on the scripts:** `progress_report_20261130/build.py` and `full_network_comparison.py` read some of the deleted checkpoints, so they can no longer be rerun in full. Their CSV and HTML outputs are the record. To refit any deleted setting, use the `src/` commands in [`docs/activity_prior_report.md`](../docs/activity_prior_report.md), or the original experiment script with the parameters logged in the kept `*.log` and `summary.json` files.
