# Total-count retraining of the ratio-based GRN experiments

> **Status (1 Dec 2026): finished.** All results are in `runs/total_20261130/`:
> - `scalar_tf_only_g_prior/`, `activity_initial/`, `activity_margin_tf_only/`: the total-count repeats of the three
>   ratio experiments.
> - `comparison/`: ratio vs total report.
> - `inputs/`: shared dispersion.
>
> The cell-level A folders were pruned: their `final_split_*` fits, conditional Wald files and validation-selected
> margin fits are kept; the screening and all-prior checkpoints and `checks/` were deleted. Logs and summaries remain.
> Outcome: with total counts the scalar model scores 0.0140 on held-out edges (ratio 0.0151), and validation selects no
> prior. The cell-level A variants stay at chance. `compare.py:score_metrics` is reused by `progress_report_20261130/`.
> New fits should use `src/train.py --size_factor total`.

This pipeline repeats the completed ratio experiments with `size_factor=total`, preserving the input cells, genes, edge split (seed 42), random initialization, parameter grids, optimizer settings and training budgets. It does not modify `src/` or overwrite the ratio results.

All total-count fits share a freshly estimated dispersion table from the same 782 control cells and total-count size factors. The cache records the AnnData hash, network hash, observation IDs, gene names and TF names. Every training entry validates the cache before using it.

The output root has separate experiment directories:

- `scalar_tf_only_g_prior/`: original scalar TF activities, 13 margin/strength settings up to 20,000 steps, Wald ranking, and one selected all-prior fit.
- `activity_initial/`: the original TF-only and Sigma + TF cell-activity variants, both `kd_zero` and `free`, with the original four-strength screening and selected full fits.
- `activity_margin_tf_only/`: 26 full TF-only activity-matrix fits across both activity modes and the original margin/strength grid, followed by two selected all-prior fits.
- `inputs/`: the shared total-count dispersion estimates.
- `checks/`: short GPU pipeline checks.
- `comparison/`: generated after training; HTML report and CSVs for validation-selected and parameter-matched comparisons against ratio.

The scalar model is selected by validation-edge AUPRC ranked by absolute Wald z. Activity-matrix models are selected by validation-edge AUPRC ranked by absolute G. Selection does not maximize the full-reference or test score. The prior/validation/test masks are unchanged: 2,025 / 682 / 680 signed edges. Candidate masks, sign conventions and treatment of dual edges match the original evaluation.

The two GPU workers use two CPU threads each. GPU 0 runs scalar-activity fits, then the initial activity series and conditional Wald diagnostics; GPU 1 runs the TF-only activity margin series. The pipeline writes `status.json`, family summaries and individual logs throughout the run, and generates the comparison automatically after both workers finish.

```bash
python experiments/total_count_retraining/prepare.py --out RUN_DIR/inputs/dispersion_total.pt
python experiments/total_count_retraining/run.py --run-dir RUN_DIR --resume
```

`RUN_DIR` must be an explicit new output root. A prepared cache may exist before the first driver invocation. Use `--plan-only` to inspect GPU assignments and commands. To resume an interrupted pipeline, ensure its previous driver has stopped, then use the same command with `--resume`. Compatible completed fits are reused and prior logs are retained. The current runner locks the output root to prevent duplicate drivers.

The HTML comparison reports the full network with top-5,000 metrics and held-out reference edges with top-1,000 metrics. Sign accuracy is computed among recalled known edges; dual edges count as correct for either sign as in `src/evaluate.py`. The matched-parameter CSV distinguishes normalization changes from changes in the validation-selected hyperparameters.

All cells participate in model fitting. Full-reference scores include prior-training edges, and the test split was inspected in earlier exploratory analyses. The scalar-model Wald approximation ignores G-prior and norm-constraint uncertainty; activity-model conditional Wald diagnostics additionally condition on fitted A and W. These scores are not calibrated significance tests.

The old 500-step debugging runs with 10,154 cells and short smoke runs are not treated as comparable trained models. The main completed experiments with 10,209 cells are the retraining targets.
