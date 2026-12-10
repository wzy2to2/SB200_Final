# Inferring Transcriptional Regulatory Networks from CRISPRi Knockdown Data

Code, fitted models and figures for our SB200 final project (Zhilei Bei and Yutong Zhou). We fit a
negative binomial model to a genome-wide CRISPRi screen in *E. coli* (10,209 lineages, 3,936 genes, 186 TF
knockdowns) and test how well it recovers the TF–gene interactions recorded in RegulonDB. We compare it with
DESeq2, with a version guided by known regulatory signs, and with a version that adds sigma-factor programs.

## Reproducing the report

All report figures and tables can be redrawn from fitted models committed in `results/`; the raw counts are
not needed for this step. Install the environment (see [Environment](#environment)), then run from the
repository root:

```bash
python reproducibility/reproduce_report.py                   # Figures 1, 2, 5, Tables 1, 2, Section 5 numbers
jupyter nbconvert --to notebook --execute reproducibility/Fig3.ipynb --output Fig3.ipynb   # Figure 3
jupyter nbconvert --to notebook --execute reproducibility/Fig4.ipynb --output Fig4.ipynb   # Figure 4
```

| Report item | What it shows | Produced by | Output |
|---|---|---|---|
| Figure 1 | Ranking by effect size selects barely expressed genes | `reproducibility/reproduce_report.py` | `reproducibility/Fig1.png` |
| Figure 2 (central) | Known edges among the top-ranked pairs: TF-only model, DESeq2, sigma-factor model | `reproducibility/reproduce_report.py` | `reproducibility/Fig2.png` |
| Figure 3 | GalR: effects and Wald z-scores of its known targets | `reproducibility/Fig3.ipynb` | `reproducibility/Fig3.png` |
| Figure 4 | Which TFs fill the top 1,000 pairs, and what kind of edges they are | `reproducibility/Fig4.ipynb` | `reproducibility/Fig4a.png`, `Fig4b.png` |
| Figure 5 | What the sigma term absorbs from two broad responses | `reproducibility/reproduce_report.py` | `reproducibility/Fig5.png` |
| Table 1 | AUPRC and top-500 recovery for each ranking | `reproducibility/reproduce_report.py` (printed) | standard output |
| Table 2 | Effect of the signed prior on validation, held-out and all edges | `reproducibility/reproduce_report.py` (printed) | standard output |
| Section 5 | How many annotated targets respond to their TF's knockdown; AUPRC with rank-3 shared programs and with per-TF rescaling | `reproducibility/reproduce_report.py` (printed) | standard output |

The fitted models these scripts read:

| File | Model |
|---|---|
| `results/grn_tf_only_total.pt`, `_wald.pt` | TF-only model (total-count size factors) and its Wald z-scores |
| `results/sigma_programs_total.pt` | Sigma-factor model, step 1: one mixture of seven sigma programs per knockdown |
| `results/grn_tf_on_sigma_total.pt`, `_wald.pt` | Sigma-factor model, step 2: TF effects refitted with the step-1 programs as a fixed offset |
| `results/grn_tf_only_total_gprior.pt`, `_wald.pt` | TF-only model with the signed RegulonDB prior, selected setting (margin 0, prior fraction 1e-2) |
| `results/grn_tf_only_total_gprior_m0.05.pt`, `_wald.pt` | The same with a stronger prior (margin 0.05), the last row of Table 2 |
| `results/global_program_total_rank3{,_loo}.pt` | Rank-3 programs shared across knockdowns, estimated from all knockdowns or without the knockdown of each scored TF (Section 5) |
| `results/grn_tf_on_global_total_rank3{,_loo}.pt`, `_wald.pt` | TF-only model refitted with those programs as a fixed offset |
| `results/deseq2.csv` | DESeq2 baseline (significant pairs, adjusted p < 0.05) |
| `results/control_mean_total.csv` | Mean normalized count of each gene in the 782 control lineages (used by Figure 1) |

### Refitting the models from the raw counts

The screen is unpublished, so its AnnData file is not included; with a copy at `data/adata_filt.h5ad`
(see [Data](#data)) and preferably a GPU, these commands refit the models above:

```bash
# TF-only model and its Wald z-scores
python src/train.py --model tf_only --size_factor total --out results/grn_tf_only_total.pt --steps2 20000
python src/uncertainty.py results/grn_tf_only_total.pt

# sigma-factor model: (1) programs and per-knockdown mixtures without TF effects, (2) TF effects on top
python src/train.py --model shared --size_factor total --w_level perturbation --steps1 5000 --steps2 2000 \
    --out results/sigma_programs_total.pt
python src/train.py --model tf_only --size_factor total --offset_from results/sigma_programs_total.pt \
    --out results/grn_tf_on_sigma_total.pt --steps2 20000
python src/uncertainty.py results/grn_tf_on_sigma_total.pt

# TF-only model with the signed prior (the prior sees only the 2,025 prior edges of the per-TF split)
python src/train.py --model tf_only --size_factor total --g_prior split --margin 0 --prior_fraction 0.01 \
    --steps2 20000 --out results/grn_tf_only_total_gprior.pt
python src/train.py --model tf_only --size_factor total --g_prior split --margin 0.05 --prior_fraction 0.01 \
    --steps2 20000 --out results/grn_tf_only_total_gprior_m0.05.pt
python src/uncertainty.py results/grn_tf_only_total_gprior.pt
python src/uncertainty.py results/grn_tf_only_total_gprior_m0.05.pt
# the hyperparameter search that chose these settings: experiments/g_prior_search/ on the G_prior branch

# rank-3 shared programs (Section 5): from all knockdowns, and without the knockdown of each scored TF
python src/global_program.py results/grn_tf_only_total.pt --rank 3 --out results/global_program_total_rank3.pt
python src/global_program.py results/grn_tf_only_total.pt --rank 3 --leave_one_out --out results/global_program_total_rank3_loo.pt
for p in rank3 rank3_loo; do
    python src/train.py --model tf_only --size_factor total --offset_from results/global_program_total_$p.pt \
        --out results/grn_tf_on_global_total_$p.pt --steps2 20000
    python src/uncertainty.py results/grn_tf_on_global_total_$p.pt
done

# recompute the control means, then redraw
python reproducibility/reproduce_report.py --write-control-means
```

Fits use a fixed seed, but results can differ slightly between machines (for example between GPUs), so a
refit may change reported numbers in the last digit.

## Repository layout

- `reproducibility/`: the code for every report figure and table, with its output
  (`reproduce_report.py` → `Fig1.png`, `Fig2.png`, `Fig5.png`, Tables 1 and 2 and the Section 5 numbers;
  `Fig3.ipynb` → `Fig3.png`, the GalR example; `Fig4.ipynb` → `Fig4a.png`, `Fig4b.png`, the top-1,000
  composition and attribution), and the plotting scripts for the presentation figures (`make_figures.py`,
  `sigma_diagnostics.py`, `make_schematic.py`), whose plotting functions `reproduce_report.py` reuses.
- `src/`: the model (`model.py`), data loading (`data.py`), dispersion estimation (`dispersion.py`), training
  (`train.py`), Wald standard errors and adjusted p-values (`uncertainty.py`), the rank-3 shared programs of
  Section 5 (`global_program.py`), RegulonDB parsing (`regulondb.py`), the signed prior on G and the split of
  RegulonDB interactions into prior, validation and held-out sets (`g_prior.py`), evaluation metrics
  (`evaluate.py`), scoring on all and held-out interactions (`evaluate_edges.py`), and the interpretation code
  behind Figure 4 (`interpretation.py`).
- `results/`: the fitted models listed above, the DESeq2 baseline, and the cell-level activity fits described
  in `docs/activity_prior_report.md` (`grn_free_*`, `grn_kd_zero_*`, `grn_baseline_ap100_*`, with their
  metrics in `edge_metrics_total.csv` and logs in `logs/`).
- `data/`: the TF list, the RegulonDB TF and sigma factor networks, and the reference networks used to
  attribute predictions in Figure 4 (`data/reference/`). The AnnData files are not included.
- `notebooks/`: data preparation (`data_preparation.ipynb`), case studies of regulons the model recovers
  (`case_studies.ipynb`), and the attribution of top predictions (`edge_attribution.ipynb`).
- `tests/check_model.py`: checks of the model, Wald and prior code on a subset of the data (needs `data/adata_filt.h5ad`; about 1 minute).
- `docs/`: the cell-level activity and signed-prior experiments (`activity_prior_report.md`), and the
  presentation figures with their captions (`docs/figures/`).

Superseded material (fits with median-of-ratios size factors, the first comparison notebook, held-out-guide
and split-half analyses, and working notes) is kept on the branch `archive/pre-cleanup`.

## Environment

Use Python 3.10 or newer. Install the packages needed by the source modules
and notebooks in your environment:

```bash
python -m pip install numpy pandas scipy scikit-learn scanpy anndata h5py torch matplotlib tqdm jupyterlab
```

A GPU is strongly recommended for fitting models; the code falls back to the
CPU, which is much slower.

## Data

Put your copy of the prepared AnnData file at `data/adata_filt.h5ad`
(10,209 cells × 3,936 genes). `data/adata_all.h5ad` is only needed to rerun
`notebooks/data_preparation.ipynb`, whose `WORKSPACE_ROOT` must be edited to
point at the raw inputs on your machine.

The screen labels rspR clones with its old name `ydfh`, while RegulonDB and the
gene matrix use `rspr`; data preparation now relabels them. A copy of
`adata_filt.h5ad` with 10,154 cells predates this fix and is missing rspr's 55
cells. To rebuild it from `adata_all.h5ad` without rerunning the notebook:

```python
import anndata as ad
tfs = open("data/tf_list.txt").read().split()
adata = ad.read_h5ad("data/adata_all.h5ad")
adata.obs["target"] = adata.obs["target"].astype(str).replace({"ydfh": "rspr"}).astype("category")
adata[adata.obs["target"].isin(tfs + ["nontargeting"])].copy().write_h5ad("data/adata_filt.h5ad")
```

## Further analyses (not in the report)

### Cell-level TF activity and the signed prior

These options are off by default; `docs/activity_prior_report.md` describes the experiments.

```bash
# --activity scalar (default) | free | kd_zero | baseline (A = a + delta, with --activity_penalty)
# --g_prior none (default) | all | split (prior on the prior part of the per-TF edge split)
python src/train.py --model tf_only --size_factor total --activity baseline --activity_penalty 100 \
    --out results/grn_baseline_ap100_total.pt --steps2 10000 --patience 200
python src/uncertainty.py results/grn_baseline_ap100_total.pt   # conditional Wald for cell-level activity

# AUPRC, top-k precision / recall / hits / sign accuracy on the full and held-out reference
python src/evaluate_edges.py results/grn_tf_only_total.pt results/grn_baseline_ap100_total.pt --out results/edge_metrics.csv
```

`bash results/logs/run_20261201.sh` refits the four final activity / G-prior models in `results/`
with the settings chosen in `experiments/`. The G-prior hyperparameter search itself lives in
`experiments/g_prior_search/holdout_prior.py` (the `experiments/` folder is on the `G_prior` branch).

### Other training options

`python src/train.py --help` lists all options, including `--depth_slope` (gene-specific depth slope),
`--guide_key spacer` (per-guide knockdown strength), `--holdout` with `--holdout_by guide` (held-out guides),
and `--model shared` with `--extra_components` (sigma programs plus free components, usable as an offset);
`uncertainty.py --cluster_key spacer` gives guide-clustered standard errors. `--offset_from` refuses an
offset computed with a different size factor or depth slope. Each checkpoint stores the TF–gene weights in
`state_dict['W']` (genes × TFs, positive = activation).

### Presentation figures

`python reproducibility/make_figures.py` and `python reproducibility/sigma_diagnostics.py` redraw the
presentation figures in `docs/figures/` from the committed fits (`make_figures.py` also needs
`data/adata_filt.h5ad`) and print the numbers behind them; `python reproducibility/make_schematic.py` draws the
activity-matrix schematic.

### Evaluation details

Candidate edges are all TF-gene pairs except self-regulatory pairs.
The reference is read from `data/tf_network.csv`. AUPRC (average precision)
and AUROC rank candidate pairs by absolute weight; sign accuracy separately
compares the sign of known reference edges with the model weights.
