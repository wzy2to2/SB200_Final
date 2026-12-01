# Cell-level TF activity and the signed G prior

*1 December 2026.* This report covers the experiments run between 29 November and 1 December 2026, which ran in `experiments/`. The experiment code and outputs are on the `G_prior` branch and are not merged into `main`. It summarizes what was tried, what held up on held-out reference edges, and how to run each model with the code that is now in `src/`. The background model and earlier results are in [`baseline_report.md`](baseline_report.md) and [`status_report.html`](status_report.html).

## Summary

- **Ranking by Wald |z| matters more than any model change tried.** On the held-out edges, every model ranked by |z| reaches an AUPRC of 0.012–0.019. Ranked by |aG| or |G|, the same models reach only 0.001–0.006.
- **The best model is still TF-only plus a global program (rank 3), ranked by |z|.** Its held-out AUPRC is 0.0190, with 60 hits in the top 1,000. Next come scalar TF-only with ratio size factors at 0.0151, and DESeq2 at 0.0131.
- **The signed G prior does not improve held-out edges.** The best validation-selected prior moves scalar TF-only from 0.0151 to 0.0155, with the same 47 hits in the top 1,000, which is within noise. Stronger priors lower held-out AUPRC to 0.0121. Their large gains on the full reference (up to 0.14) come from scoring edges the prior was trained on.
- **A free cell-level activity matrix fails.** With free A, kd_zero A, or either combined with sigma factors, held-out AUPRC is 0.0009–0.0012, the level of random ranking (0.0009), under every prior setting and every ranking.
- **Penalizing A back towards one activity per TF only recovers the scalar model.** With A = a + δ and a strong penalty on δ, the best held-out AUPRC is 0.0122 (λ = 100, conditional |z|). That is slightly below scalar TF-only (0.0140 with the same size factors). At that penalty A varies by less than 1% within controls, so the model has effectively become the scalar model.

## Models

All models are the negative-binomial GRN of `src/model.py`:

    log mu_ig = log s_i + log (W P)_ig + beta_strain(i),g + sum_j A_ij G_jg,   ||G_j|| = 1

They differ in how the activity matrix A (cells × TFs) is parameterized, and in whether G carries a sign prior.

| `--activity` | A | Notes |
|---|---|---|
| `scalar` (default) | A_ij = a_j, 0 for the knocked-down TF | The original model. For TF-only it is equivalent to a per-gene DESeq2-style GLM. |
| `free` | A_ij ≥ 0, free | One value per cell and TF. |
| `kd_zero` | as `free`, with A_ij = 0 for the knocked-down TF | |
| `baseline` | A_ij = a_j + δ_ij ≥ 0, 0 for the knocked-down TF | Adds the penalty `--activity_penalty` × mean(δ²) to the per-entry loss. |

TFs without knockdown cells keep A = 0 in every mode.

**Converting the activity penalty to a prior SD.** λ ≈ 0.0235 / σ², where σ is the prior SD of δ. So λ = 0.3 means σ ≈ 0.28, λ = 1 means σ ≈ 0.15, λ = 10 means σ ≈ 0.05, and λ = 100 means σ ≈ 0.015.

**Signed G prior (`--g_prior`).** The prior adds λ_G · Σ relu(margin − sign_jg G_jg)² over RegulonDB edges annotated as activation or repression. λ_G is set so that the prior equals `--prior_fraction` times the initial NLL. The prior can use every signed edge (`all`), or only the prior part of a per-TF split (`split`). The split is in `src/g_prior.py`, with seed 42:
- 2,025 prior edges, 682 validation edges and 680 test edges.
- Each TF keeps at least one edge in the prior.
- Dual edges are never in the prior.

**Edge scores.** These are used for ranking:
- **|W|.** state_dict['W'] = a_j G_jg. For cell-level A, a_j is the mean activity over control cells. The progress tables call this |aG|.
- **|G|.**
- **|z|.** For scalar activity, the exact per-gene Wald statistic of a_j G_jg. For cell-level A, a conditional Wald statistic of G with the fitted A and W held fixed. The conditional version is a ranking score only, not a calibrated p-value.

## Evaluation

`src/evaluate_edges.py` scores every checkpoint in three scopes. Self-regulatory pairs are never candidates.

| Scope | Positives | Candidates | Random AUPRC | Use |
|---|---|---|---|---|
| full | all 3,621 RegulonDB edges | 731,910 | 0.0049 | Comparable with earlier reports. It includes the edges a prior was trained on, so prior fits look better than they are. |
| holdout | 680 test edges | 728,597 (unannotated pairs plus test edges; other known edges and dCas9/TetR removed) | 0.0009 | The fair comparison. |
| validation | 682 validation edges | built the same way | 0.0009 | Hyperparameter selection only. |

Metrics are AUPRC and AUROC over all candidates, plus the precision, recall, hits and sign accuracy of the top 1,000 and top 5,000 pairs. The column `prior_positives` counts how many of a scope's positive edges the fit's prior saw. A value of 0 means the scope is clean for that fit.

**Caveat.** The test edges were looked at while these experiments were being developed. The held-out numbers are therefore exploratory, not a final untouched test.

## Results

Each row is the setting with the best validation AUPRC within its family and ranking score. "total" and "ratio" are the size factors. Numbers come from `experiments/progress_report_20261130/` (`all_metrics.csv`, `selected_metrics.csv`, `report.html`).

### Held-out test edges (680 positives, random AUPRC 0.0009)

| Model | Size factors | Selected setting | Score | AUPRC | Hits, top 1k | Hits, top 5k | Sign acc. (top 5k) |
|---|---|---|---|---|---|---|---|
| TF-only + global program rank 3 | total | — | \|z\| | **0.0190** | **60** | 98 | 0.85 |
| Scalar a + G prior | ratio | m = 0, f = 0.01 | \|z\| | 0.0155 | 47 | 96 | 0.84 |
| TF-only (no prior) | ratio | — | \|z\| | 0.0151 | 47 | 97 | 0.85 |
| TF-only (no prior); scalar + G prior selects no prior | total | m = 0, f = 0 | \|z\| | 0.0140 | 46 | 92 | 0.85 |
| DESeq2 | — | — | \|log2FC\| | 0.0131 | 41 | 75 | 0.84 |
| a + δ, strong penalty, no prior | total | λ = 100 | conditional \|z\| | 0.0122 | 39 | 81 | 0.85 |
| a + δ, strong penalty, no prior | total | λ = 10 | \|G\| | 0.0055 | 26 | 43 | 0.95 |
| LASSO | — | — | \|coef\| | 0.0028 | 18 | 34 | 0.85 |
| TF-only | ratio | — | \|aG\| | 0.0025 | 5 | 23 | 0.87 |
| Scalar a + G prior | total | m = 0.05, f = 1e-6 | \|aG\| | 0.0022 | 5 | 22 | 0.86 |
| a + δ, weak penalty (≤ 0.1) + G prior | total | λ = 0.1, m = 0, f = 1e-6 | \|aG\| | 0.0017 | 5 | 14 | 0.86 |
| Sigma + TF | ratio | — | \|aG\| | 0.0016 | 2 | 18 | 0.89 |
| Cell A kd_zero + G prior | total | m = 0, f = 1e-4 | conditional \|z\| | 0.0011 | 3 | 14 | 0.79 |
| Cell A free + G prior | total | m = 0, f = 0.01 | conditional \|z\| | 0.0010 | 1 | 7 | 0.57 |
| Sigma + cell A (kd_zero or free) + G prior | both | various | any | 0.0009–0.0012 | 0–3 | 0–10 | — |

### Full reference (3,621 positives, random AUPRC 0.0049)

| Model | Size factors | Score | AUPRC | Hits, top 5k | Sign acc. | Prior edges in scope |
|---|---|---|---|---|---|---|
| TF-only + global program rank 3 | total | \|z\| | 0.0721 | 616 | 0.89 | 0 |
| TF-only | ratio | \|z\| | 0.0590 | 580 | 0.89 | 0 |
| TF-only | total | \|z\| | 0.0567 | 563 | 0.89 | 0 |
| Scalar a + G prior, m = 0, f = 0.01 (validation choice) | ratio | \|z\| | 0.0518 | 522 | 0.95 | 2,025 |
| Scalar a + G prior, m = 0.05, f = 0.01 (strongest) | ratio | \|z\| | 0.1405 | 1,059 | 0.98 | 2,025 |
| Scalar a + G prior, strongest | total | \|z\| | 0.1189 | — | — | 2,025 |
| a + δ, λ = 100 | total | conditional \|z\| | 0.0481 | 490 | 0.88 | 0 |
| DESeq2 | — | \|log2FC\| | 0.0466 | 466 | 0.86 | 0 |
| Cell A (free / kd_zero), validation choice | both | any | 0.004–0.020 | 4–60 | — | 2,025 |

The strongest prior's full-reference gain is leakage: on held-out edges the same fit scores 0.0121, compared with 0.0151 for no prior.

### G-prior grid for the scalar model (|z|, ratio size factors)

Grid: margins 0, 0.005, 0.02, 0.05 × fractions 1e-6, 1e-4, 1e-2, plus no prior. With f ≤ 1e-4 a fit is indistinguishable from no prior. The table shows the informative points.

| Margin | Fraction | Validation | Holdout | Full |
|---|---|---|---|---|
| — | 0 | 0.0198 | 0.0151 | 0.0590 |
| 0 | 1e-4 | 0.0199 | 0.0152 | 0.0567 |
| 0 | 1e-2 | **0.0200** | **0.0155** | 0.0518 |
| 0.005 | 1e-2 | 0.0198 | 0.0151 | 0.0553 |
| 0.02 | 1e-2 | 0.0187 | 0.0141 | 0.0991 |
| 0.05 | 1e-2 | 0.0167 | 0.0121 | 0.1405 |

Size factors from total counts give the same pattern, one step lower: the no-prior fit scores 0.0140 on held-out edges and is the validation choice.

At margin 0, the scores rise slightly but steadily with the fraction, and the best point sits on the edge of the grid. Fractions above 1e-2 at margin 0 have not been tried.

### Activity penalty for A = a + δ (kd_zero, total size factors, no prior, 10,000 steps)

| λ | Prior SD of δ | Validation, cond. \|z\| | Holdout, cond. \|z\| | Holdout, \|aG\| | Full, cond. \|z\| | Median corr(G, scalar G) | CV of A in controls |
|---|---|---|---|---|---|---|---|
| 0.3 | 0.28 | 0.0100 | 0.0091 | 0.0036 | 0.0386 | 0.58 | 0.031 |
| 1 | 0.15 | 0.0146 | 0.0121 | 0.0050 | 0.0460 | 0.66 | 0.022 |
| 3 | 0.09 | 0.0143 | 0.0117 | 0.0049 | 0.0456 | 0.59 | 0.022 |
| 10 | 0.05 | 0.0142 | 0.0120 | 0.0055 | 0.0464 | 0.84 | 0.000 |
| 100 | 0.015 | 0.0149 | 0.0122 | 0.0054 | 0.0481 | 0.88 | 0.000 |

How to read this table:
- **Weak penalties (λ ≤ 0.1, the earlier sweep).** Held-out AUPRC was 0.0014–0.0017. The cell deviations δ absorb the knockdown signal.
- **Strong penalties.** They push A back to a single activity per TF and G back towards the scalar G, and the scores approach the scalar model's.
- **Convergence.** None of these fits converged within 10,000 steps; at λ = 100 the learning rate had been halved only twice. Training them longer, or warm-starting from the scalar fit, could close part of the gap to 0.0140.
- **Conditional Wald.** It needed the activity columns mean-centred (now the default). Without centring, a nearly constant A makes the information matrix numerically singular and every score comes out NaN.

### Final fits in `results/` (refitted with `src/`, total size factors)

Each activity option was refitted once with `src/`, using the setting chosen on validation edges in the experiments. The prior uses `--g_prior split`, so test edges stay unseen. The command is `bash results/logs/run_20261201.sh`, with logs in `results/logs/`. Metrics are in `results/edge_metrics_total.csv`. Each fit took 3–5 minutes on one L40S, plus a few minutes for the Wald step.

| File | Activity | G prior | Holdout AUPRC, \|z\| | Hits, top 1k | Full AUPRC, \|z\| | Experiment value (holdout) |
|---|---|---|---|---|---|---|
| `grn_tf_on_global_total_rank3.pt` (existing reference) | scalar + global program | none | **0.0190** | 60 | 0.0721 | — |
| `grn_tf_only_total.pt` (existing reference) | scalar | none | 0.0140 | 46 | 0.0567 | — |
| `grn_tf_only_total_gprior.pt` | scalar | split, m = 0, f = 0.01 | 0.0141 | 46 | 0.0501* | 0.0141 |
| `grn_baseline_ap100_total.pt` | a + δ, λ = 100 | none | 0.0123 | 41 | 0.0474 | 0.0122 |
| `grn_kd_zero_total_gprior.pt` | kd_zero | split, m = 0, f = 1e-4 | 0.0011 | 5 | 0.0051* | 0.0011 |
| `grn_free_total_gprior.pt` | free | split, m = 0, f = 0.01 | 0.0010 | 2 | 0.0039* | 0.0010 |

\* These fits saw the 2,025 prior edges, which are part of the full reference.

The `src/` refits reproduce the experiment numbers to within 0.0001, even though the two code paths use slightly different optimizer settings (see "Differences from the experiment code"). Ranked by |W| instead, a + δ reaches 0.0056 on held-out edges (56 hits in the top 5k), against 0.0022 for scalar TF-only. So among the |W| rankings it is the best, but it is still far behind any |z| ranking.

## Conclusions

1. **Keep scalar activity with Wald |z| as the main model.** The global-program offset is the only change that has improved held-out edges: 0.0190 compared with 0.0140, with the same total size factors.
2. **The sign prior is neutral at best.** It constrains the sign of known edges, but it does not tell the model which unseen pairs are edges, so held-out ranking does not improve. Report the full-reference numbers of prior fits only next to their held-out numbers.
3. **Free cell-level activity is not identifiable from this data.** A free per-cell A trades off against G and destroys the knockdown contrast that identifies edges. Constraining it enough to work makes it the scalar model again. A cell-level design would need a restricted form, for example:
   - per-cell knockdown strength κ_i on the knocked-down TF only;
   - A = a · exp(u) with u shared within a perturbation;
   - a low-rank nuisance term in place of a free A.
4. **Possible follow-ups:**
   - extend the margin-0 fraction grid (0.03, 0.1, 0.3, 1);
   - warm-start a + δ from the scalar fit and train it to convergence;
   - compute a per-TF bootstrap interval for the held-out AUPRC differences, since +0.0004 is not a meaningful gain.

## How to run

All commands run from the repository root, in the environment described in the README. A GPU is assumed. New fits use total-count size factors (`--size_factor total`); the ratio results above are kept only for comparison, and new ratio fits are not planned.

### Checks

    python tests/check_model.py

This takes a few minutes on a 200-cell subset and checks that:
- each activity mode reproduces the scalar model when A follows the scalar pattern;
- the projections enforce the constraints, and fits with the G prior lower the prior;
- the conditional Wald z equals the scalar Wald z in that case;
- the edge split is disjoint and reproducible.

### Single fits

    # scalar TF-only (unchanged; bit-identical to the code before this integration)
    python src/train.py --model tf_only --size_factor total --out results/grn_tf_only_total.pt --steps2 20000

    # scalar + G prior on the split's prior edges
    python src/train.py --model tf_only --size_factor total --g_prior split --margin 0 --prior_fraction 0.01 \
        --out results/grn_scalar_prior_total.pt --steps2 20000

    # cell-level activity, with or without the prior
    python src/train.py --model tf_only --size_factor total --activity kd_zero --g_prior split \
        --margin 0 --prior_fraction 1e-4 --out results/grn_kd_zero.pt --steps2 10000
    python src/train.py --model tf_only --size_factor total --activity free --out results/grn_free.pt --steps2 10000

    # A = a + delta with a strong penalty (the best cell-level design so far)
    python src/train.py --model tf_only --size_factor total --activity baseline --activity_penalty 100 \
        --out results/grn_baseline_ap100.pt --steps2 10000

    # sigma programs with cell-level activity
    python src/train.py --model sigma --size_factor total --w_level perturbation --activity kd_zero \
        --g_prior split --out results/grn_sigma_kd_zero.pt --steps1 5000 --steps2 20000

    # |z| for any of them: exact Wald for scalar activity, conditional Wald otherwise
    python src/uncertainty.py results/grn_baseline_ap100.pt      # -> results/grn_baseline_ap100_wald.pt

**New train.py options:**

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--activity` | `scalar` / `free` / `kd_zero` / `baseline` | `scalar` | How A is parameterized. |
| `--activity_penalty` | number | 0 | Weight on mean(δ²); `baseline` only. |
| `--g_prior` | `none` / `all` / `split` | `none` | Which signed edges the prior uses. |
| `--margin` | number | 0 | Margin in the sign prior. |
| `--prior_fraction` | number | 0.01 | Prior weight as a fraction of the initial NLL; only used with `--g_prior all` or `split`. |
| `--split_seed` | integer | 42 | Seed of the per-TF edge split. |
| `--network` | path | `data/tf_network.csv` | Signed network the prior reads. |
| `--patience` | steps | 100 | Plateau window before the learning rate is halved. |

**Option interactions:**
- `--holdout` also works with cell-level activity: held-out cells get their A or δ folded in on even genes, and are scored on odd genes.
- `--guide_key` works only with `scalar`.

**What the checkpoint stores:**
- `A`: the activity matrix, for cell-level activity.
- `lam_G`: the prior weight λ_G.
- `prior_edges`, `validation_edges`, `test_edges`: the edge sets as genes × TFs, when a prior is used.
- `config`: the full set of options.

### Choosing the prior on withheld edges (experiments only)

The hyperparameter search is an experiment script, not part of `src/`. Its outputs go under `experiments/`, while `results/` holds only the final fits.

    python experiments/g_prior_search/holdout_prior.py --run_dir experiments/g_prior_search/runs/scalar_total --gpus 0 1 \
        -- --model tf_only --size_factor total --steps2 20000
    python experiments/g_prior_search/holdout_prior.py --run_dir experiments/g_prior_search/runs/baseline_ap100_total --gpus 0 1 --refit_all \
        -- --model tf_only --size_factor total --activity baseline --activity_penalty 100 --steps2 10000

What the script does:
- It fits the grid with `--g_prior split`: by default margins 0, 0.005, 0.02, 0.05 × fractions 1e-6, 1e-4, 1e-2, plus no prior. Change the grid with `--margins` and `--fractions`.
- It runs the Wald step for each fit, picks the best validation AUPRC (`--select_score`, default |z|), and reports that fit on the test edges and the full reference.
- `--refit_all` also refits the selected setting with every signed edge in the prior.
- Arguments after `--` go to `train.py` unchanged. Grid points already finished in `run_dir` are reused.

It writes into `run_dir`:
- one checkpoint, Wald file and log per grid point;
- `metrics.csv`, with every fit, scope, ranking and k;
- `summary.json`.

### Scoring

    python src/evaluate_edges.py results/grn_tf_only_total.pt results/grn_baseline_ap100_total.pt \
        --out results/edge_metrics.csv

The script scores each checkpoint in the full, holdout and validation scopes. It uses |W| and |G|, plus |z| when `<checkpoint>_wald.pt` exists, at top-k 1,000 and 5,000 (`--top_k`). It also reads the earlier experiment checkpoints and reproduces the numbers in this report, for example 0.0140 / 0.0567 for TF-only with total size factors and 0.0155 / 0.0518 for scalar + G prior.

### Differences from the experiment code

The experiment scripts remain under `experiments/` with their run outputs:
- `tf_only_g_prior/sweep.py`
- `activity_matrix/train.py`
- `activity_baseline/train.py`

The `src/` versions use the shared `fit()` in `src/train.py`, so new fits will not match those checkpoints exactly:

| Setting | `src/` | Activity experiments |
|---|---|---|
| Learning rate for P (TF-only) | 0.01 | 0.003 |
| Plateau window | 100 steps; use `--patience 200` to match | 200 steps |
| Learning-rate halving | active parameter groups only | all groups |
| Adam momentum at P = 0 | reset | not reset |
| Dispersion | estimated afresh for each fit | loaded from a reference checkpoint |
| `--model sigma` with cell-level A | starts with a sigma-only stage, TF term off, as in the original sigma model | trained jointly from the start |

The scalar G-prior sweep already used the shared `fit()`, so it differs only in the dispersion.
