# Activity-matrix prototype

> **Status (1 Dec 2026): finished; superseded by `src/`.** `ActivityGRN` is now `src/train.py --activity free|kd_zero`.
> The conditional Wald is `src/uncertainty.py` (activity columns centred by default), and edge evaluation is
> `src/evaluate_edges.py`. Kept for its results, all with ratio size factors:
> - `runs/edge_holdout_20261129/`: initial series. TF-only and Sigma + TF, `free` and `kd_zero`, four prior strengths
>   (2,000-step screening), then 10,000-step final fits and conditional Wald. The kept checkpoints are the
>   `final_split_*` fits and their `wald_*` files. The screening and all-prior checkpoints were deleted; logs and
>   `summary.json` remain.
> - `runs/margin_sweep_20261129/`: TF-only margin × strength grid for both modes. Only the validation-selected
>   checkpoints are kept; logs and `summary.json` remain.
> - The first 500-step prototype fits on the old data were deleted. The commands below are historical.
>
> Outcome: every free or kd_zero variant is at chance on held-out edges (AUPRC 0.0009–0.0012).
> `activity_baseline/` and `tf_only_g_prior/` still import `activity_model.py` and `conditional_wald.py`.
> Summary: [`docs/activity_prior_report.md`](../../docs/activity_prior_report.md).

This isolated prototype extends `src/model.py`'s GRN with a nonnegative observation-by-TF activity matrix. `free` leaves all entries nonnegative; `kd_zero` sets each observation's knocked-down TF activity to zero. It supports `tf_only` and `sigma`, with observation-level or perturbation-level sigma weights. The existing source models and results are unchanged.

Run from the repository root in the project's Python environment:

```bash
python experiments/activity_matrix/check.py
python experiments/activity_matrix/train.py --model tf_only --activity-mode kd_zero --steps 500 --out experiments/activity_matrix/runs/prototype_20261129/tf_kd_zero.pt
python experiments/activity_matrix/train.py --model sigma --w-level perturbation --activity-mode kd_zero --steps 500 --out experiments/activity_matrix/runs/prototype_20261129/sigma_kd_zero.pt
```

Use `--activity-mode free` for the other activity constraint. `--prior-fraction` sets the initial total G penalty relative to initial NLL (default 0.01). `--sigma-fraction` controls the existing sigma penalty using the normalization in `src/train.py`. These are exploratory strengths, not calibrated defaults. The output file must not exist. Model training uses all observations and dispersion estimates from the matching size-factor legacy checkpoint. A matching cell count does not prove that the same control cells were used.

The checkpoint contains `G` (TF by gene), `state_dict['W']` (gene by TF for existing edge-matrix readers), `A` (observation by TF), the aligned `obs` metadata, condition means, names, parameters, and training history. `ActivityGRN.export_TF_activity` can export all observations or group means. The exported `G` has unit-norm TF rows; it is not a knockdown log-fold change.

Use `--edge-split all` to apply the prior to every known signed edge. With `--edge-split split --split-seed 42`, signed edges are partitioned by TF into prior, validation and test sets; each TF retains at least one prior edge, so TFs with only one known signed edge are not evaluated. Dual edges are excluded from the direction prior. Split masks are stored in each checkpoint. Use `edge_evaluation.py CHECKPOINT --part validation` for tuning; reserve `--part test` for the selected model. Evaluation compares held-out known edges against unannotated pairs, excluding other known pairs, dual edges, self-edges and excluded genes. Unannotated pairs are not guaranteed negatives.

A held-out cell needs its own activity estimated from a separate set of genes before scoring; training loss is not an out-of-sample metric. Integration into `src/` remains future work. The initial prototype fits preceded the correction of `adata_filt.h5ad` and are debugging runs.

`conditional_wald.py CHECKPOINT --out SCORES.pt` calculates an approximate `G / SE` ranking from the negative-binomial Fisher information. It conditions on the fitted `A` and `W` and includes gene-specific `P` and strain offsets as nuisance parameters. It ignores uncertainty in `A` and `W`, the unit-norm constraint, the signed penalty, size factors and dispersion. Do not interpret these scores as calibrated p-values. Genes with a scaled information matrix whose smallest-to-largest eigenvalue ratio is at most 1e-6 are unscorable; the eigenvalues and coverage are saved. `edge_evaluation.py CHECKPOINT --part test --wald SCORES.pt` compares `|G|` and `|z|` over the same candidate space, reporting AUPRC and top-5,000 precision, recall and direction accuracy. Top-5,000 direction accuracy uses only held-out known edges among the selected predictions; its denominator is reported as `known_hits`.

`run_sweep.py` runs strengths 0, 1e-6, 1e-4 and 1e-2 for each architecture/activity combination, chooses by validation average precision, then fits the selected setting on the fixed split and with all signed edges. The split fit alone provides an independent test-edge score. Its 2,000-step tuning fits and 10,000-step final fits can also stop early using the documented learning-rate plateau rule; convergence must be checked from each run's log.

`train.py --margin M` uses `sum(relu(M - sign * G)^2)` over prior edges only, allowing nonzero signed margins. `run_margin_sweep.py` compares margins 0, 0.005, 0.02 and 0.05 with prior fractions 1e-6, 1e-4 and 1e-2, plus a no-prior control, for each TF-only activity mode. Each fit runs up to 10,000 steps. The prior fraction fixes the initial penalty as a share of NLL, so the absolute coefficient `lambda_G` varies with margin and is saved in the checkpoint. Each selected setting is also fitted with all signed prior edges. The split has been inspected in previous experiments, so its final test scores are exploratory rather than a pristine external validation.

If the job is interrupted, rerun `run_margin_sweep.py` with the same `--run-dir` and `--steps` plus `--resume`. Completed compatible checkpoints are reused; incomplete fits receive a new retry log and are restarted. Existing files are not overwritten.
