# Baseline activity prototype

> **Status (1 Dec 2026): finished; superseded by `src/`.** The model is now
> `src/train.py --activity baseline --activity_penalty L`, and `diagnose.py` has no `src/` equivalent yet.
> Kept for its results, all TF-only `kd_zero` with total size factors:
> - `runs/sweep_local_20261130/`: 40 fits, activity penalty 0, 0.001, 0.01, 0.1 × no prior plus a 3 × 3 margin/strength
>   grid. Run with `run_local_sweep.sh`. Held-out AUPRC is at most 0.0020 over all 40 fits (0.0017 for the validation choice);
>   no conditional Wald was run. Only the selected `task_31` and `task_36` keep `model.pt`; every task keeps `train.log`
>   and `validation.json`.
> - `runs/strong_penalty_20261130/`: penalty 0.3, 1, 3, 10, 100 with no prior. Run with `run_strong_penalty.sh`;
>   each `ap_*` folder holds `model.pt`, `wald.pt` (centred conditional Wald), `validation.json` and `diagnose.json`.
>   The best is λ = 100 at 0.0122 held-out AUPRC by conditional |z|, slightly below scalar TF-only (0.0140).
>   These fits did not converge within 10,000 steps.
>
> The `sweep.sbatch` described below no longer exists. The 40-fit sweep was run with `run_local_sweep.sh` inside an
> interactive allocation.
> Summary: [`docs/activity_prior_report.md`](../../docs/activity_prior_report.md).

This separate experiment uses the existing data, GRN components and signed-edge
split. It jointly learns the shared TF activities and cell-specific deviations:

    A_ij = a_j + delta_ij, with a_j >= 0 and A_ij >= 0.

All baseline fits use total-count size factors, scaled to have a control-cell
geometric mean of one; `dcas9` and `tetr` are excluded from the count totals.
Dispersion is loaded from `results/grn_tf_only_total.pt` and its configuration
is checked before fitting.

The targeted TF's activity is fixed to zero, so its delta is `-a_j`. The loss
adds `activity_penalty` times the mean squared delta, excluding each targeted
TF entry. This is
a zero-centered Gaussian penalty on the unconstrained deviations. Nonnegative
activity imposes a lower bound on delta, so fitted deviations are constrained
and their empirical distribution need not be Gaussian. The penalty is on the
scale of the per-entry negative log-likelihood; its default 0.01 is an
exploratory choice, not a calibrated variance.

The shared `a_j` is a model reference, not necessarily the mean control
activity. The gene-specific baseline expression and common TF activity can
remain confounded; shrinkage does not establish absolute biological activity or
guarantee identifiability. A hard KD zero assumes complete loss of activity.

The checkpoint stores the actual `A`, `activity_baseline`, model parameters,
observations and prior split in the same format as the activity-matrix
prototype. Existing edge evaluation can read `G`. Output paths must be new.
The implementation imports the existing `activity_matrix` and `src` modules;
it does not alter them. Its fit uses all cells, so training loss alone is not
evidence of generalization. The existing edge split has been inspected in
earlier experiments and should be treated as exploratory.

Example from the repository root after obtaining a separate GPU allocation:

```bash
python -u experiments/activity_baseline/train.py --model tf_only \
  --activity-mode kd_zero --size-factor total --edge-split split --split-seed 42 \
  --margin 0.005 --prior-fraction 1e-6 --activity-penalty 0.01 \
  --steps 10000 --out experiments/activity_baseline/runs/kd_zero_split.pt
```

Alternatively, submit a separate Slurm job from the repository root:

```bash
sbatch experiments/activity_baseline/train.sbatch
```

The script requests one GPU, four CPUs, 30 GB of memory and three hours.
Output is stored in `runs/job_<job_id>/model.pt` and
Slurm logs are written in the submission directory. The script uses
`$HOME/python_env/grn/bin/python` by default; set `PYTHON_BIN` before
submitting to use another environment. Training arguments can be supplied
after the script name, for example `--activity-penalty 0.001`; they override
the corresponding defaults. Slurm resource options go before the script name,
for example `sbatch --time=04:00:00 experiments/activity_baseline/train.sbatch`.

For a parameter sweep, submit from the repository root (historical: `sweep.sbatch` was removed;
use `bash experiments/activity_baseline/run_local_sweep.sh RUN_DIR "0 1"` inside a GPU allocation):

```bash
sbatch experiments/activity_baseline/sweep.sbatch
```

The single job runs 40 TF-only, KD-zero fits: four activity penalties
(`0`, `0.001`, `0.01`, `0.1`) crossed with a no-direction-prior control and
nine combinations of margins (`0`, `0.005`, `0.02`) and prior fractions
(`1e-6`, `1e-4`, `1e-2`). Each fit uses seed 0, split seed 42, and at most
10,000 steps. The zero activity penalty has no Gaussian shrinkage and serves
as a control. By default the job requests four GPUs, 16 CPUs, 120 GB and four
hours, and runs up to four fits in parallel. Runtime for this model is
unmeasured. To use one GPU and run the fits sequentially, for example:

```bash
sbatch --gres=gpu:1 --cpus-per-task=4 --mem=30G --time=08:00:00 experiments/activity_baseline/sweep.sbatch
```

The script runs one worker per GPU exposed by Slurm. Each worker processes its
assigned fits sequentially. Multi-GPU allocations may take longer to schedule.
Slurm emails the configured address when the job starts, ends, fails, is
requeued, or reaches 90% of its time limit. Individual fits do not send email.

Each fit creates `runs/sweep_<job_id>/task_<task_id>/` with `model.pt`,
`validation.json` and `train.log`; the log records the parameter combination.
The validation score ranks `|G|` on held-out known edges against unannotated
pairs; it does not assess cell-level prediction and unannotated pairs are not
confirmed negatives. This split has been inspected in earlier experiments, so
results are exploratory. No test-edge scores or automatic winner selection are
performed. The script refuses to reuse an existing job directory; after a
failed fit, inspect its output and use the single-fit script with the
corresponding parameters if needed.
