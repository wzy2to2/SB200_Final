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
| `results/grn_sigma_total.pt` | Sigma-factor model as proposed, with one mixture per lineage (not used in the report) |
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

# sigma-factor model as proposed, one mixture per lineage, fitted jointly
python src/train.py --model sigma --size_factor total --steps1 5000 --steps2 20000 --out results/grn_sigma_total.pt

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

- `src/`: GRN model (`model.py`), data loading (`data.py`), dispersion
  estimation (`dispersion.py`), training (`train.py`), Wald uncertainty for the
  TF-only model and conditional Wald for cell-level activity (`uncertainty.py`),
  empirical Bayes shrinkage of TF effects (`shrinkage.py`), held-out prediction
  scored per TF (`heldout.py`), split-half reproducibility across guides
  (`reproducibility.py`), a robust low-rank response shared across knockdowns
  (`global_program.py`), RegulonDB (`regulondb.py`), the signed G prior and
  held-out edge split (`g_prior.py`), operon proxy (`operons.py`), evaluation
  metrics (`evaluate.py`), full / held-out edge scoring (`evaluate_edges.py`) and
  biological interpretation and edge attribution (`interpretation.py`).
- `data/`: prepared TF-gene, sigma factor-gene networks, TF list, E. coli gene
  coordinates, and local AnnData datasets. The large `.h5ad` files are excluded from Git.
- `results/`: DESeq2, GRN_lasso, and our fitted model results used for comparisons;
  `results/holdout/` holds fits with 20% of cells held out.
- `notebooks/data_preparation.ipynb`: preparation workflow for the analysis
  inputs by Yutong.
- `notebooks/comparison.ipynb`: loads model weights, calculates summary
  statistics, and plots precision–recall and ROC curves.
- `notebooks/case_studies.ipynb`: regulons the TF-only Wald model recovers
  cleanly (lacI, galR, trpR, metJ and a wider gallery): W and Wald z
  distributions, target tables, comparison with DESeq2 and per-TF top-k recovery.
- `notebooks/edge_attribution.ipynb`: which TFs fill the global top-K ranking and
  the attribution of predicted edges to direct, indirect, polar, ppGpp, sigmulon
  and stress-downstream references. Shared code is in `src/interpretation.py`;
  the reference networks other than `data/tf_network.csv` are in `data/reference/`.
- `reproducibility/`: one script or notebook per report figure and its output
  (`reproduce_report.py` → `Fig1.png`, `Fig2.png`, `Fig5.png` and Tables 1 and 2;
  `Fig3.ipynb` → `Fig3.png`, galR W and Wald z distributions with the ranks of its
  targets; `Fig4.ipynb` → `Fig4a.png`, `Fig4b.png`, the top-1,000 composition and
  attribution).
- `tests/check_model.py`: quick checks of the model code.
- `docs/`: implementation plan, baseline report, status report (all variants
  and results) and the working presentation draft (`presentation_draft.html`);
  `docs/figures/` holds slide figures, their captions (`captions.md`) and the
  scripts that draw them (`make_figures.py`, `sigma_diagnostics.py` for the
  sigma-factor model, `make_schematic.py`).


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

The commands below reproduce the other variants we tried and the slide figures. Working notes, the
status report and the presentation draft are in `docs/`.

### Fitting models

Run from the repository root:

```bash
python tests/check_model.py                      # quick checks, about 1 minute

python src/train.py --model tf_only --out results/grn_tf_only.pt --steps2 20000
python src/train.py --model sigma   --out results/grn_sigma.pt --steps1 5000 --steps2 20000
python src/uncertainty.py results/grn_tf_only.pt   # Wald SE, z and BH padj -> results/grn_tf_only_wald.pt

# held-out fits used by the notebook's held-out section
python src/train.py --model null    --out results/holdout/grn_null_ho.pt    --holdout 0.2 --steps2 20000
python src/train.py --model tf_only --out results/holdout/grn_tf_only_ho.pt --holdout 0.2 --steps2 20000
python src/train.py --model sigma   --out results/holdout/grn_sigma_ho.pt   --holdout 0.2 --steps1 5000 --steps2 20000
```

Variants (all off by default):

```bash
# total-count size factors: fits better than median of ratios (proposed default)
python src/train.py --model tf_only --size_factor total --out results/grn_tf_only_total.pt --steps2 20000
python src/uncertainty.py results/grn_tf_only_total.pt

# robust rank-3 response shared across knockdowns, then TF effects refitted on top of it
python src/global_program.py results/grn_tf_only_total.pt --rank 3 --out results/global_program_total_rank3.pt
python src/train.py --model tf_only --size_factor total --offset_from results/global_program_total_rank3.pt \
    --out results/grn_tf_on_global_total_rank3.pt --steps2 20000
python src/uncertainty.py results/grn_tf_on_global_total_rank3.pt
```

Cell-level TF activity and the signed G prior (all off by default; see
`docs/activity_prior_report.md`):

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

Held-out guides and split-half reproducibility (no RegulonDB involved):

```bash
# hold out one guide per TF and 20% of control guides; score raw and shrunk effects per TF
python src/train.py --model null    --holdout 0.2 --holdout_by guide --out results/holdout/grn_null_guide_ho.pt    --steps2 20000
python src/train.py --model tf_only --holdout 0.2 --holdout_by guide --out results/holdout/grn_tf_only_guide_ho.pt --steps2 20000
python src/uncertainty.py results/holdout/grn_tf_only_guide_ho.pt
python src/shrinkage.py results/holdout/grn_tf_only_guide_ho.pt      # posterior mean, SD and lfdr -> *_eb.pt
python src/heldout.py results/holdout/grn_tf_only_guide_ho.pt --null results/holdout/grn_null_guide_ho.pt \
    --eb results/holdout/grn_tf_only_guide_ho_eb.pt --out results/holdout/heldout_gain_guide.csv

# fit two disjoint halves of each TF's guides, then compare their rankings
python src/train.py --model tf_only --holdout 0.5 --holdout_by guide --out results/holdout/grn_tf_only_halfA.pt --steps2 20000
python src/train.py --model tf_only --holdout 0.5 --holdout_by guide --holdout_complement \
    --out results/holdout/grn_tf_only_halfB.pt --steps2 20000
# (run uncertainty.py and shrinkage.py on both halves first)
python src/reproducibility.py results/holdout/grn_tf_only_halfA.pt results/holdout/grn_tf_only_halfB.pt \
    --out results/holdout/reproducibility_by_tf.csv
```

Only the two CSV summaries are kept in the repository; the checkpoints can be
regenerated with the commands above.

Other options: `--depth_slope` (gene-specific depth slope), `--guide_key spacer`
(per-guide knockdown strength), `--model shared` with `--w_level perturbation`
and `--extra_components` (sigma programs without TF effects, usable as an
offset), and `uncertainty.py --cluster_key spacer` (guide-clustered standard
errors). `--offset_from` refuses an offset computed with a different size
factor or depth slope. `python src/train.py --help` lists all options. Each checkpoint stores the
TF–gene weights in `state_dict['W']` (genes × TFs, positive = activation),
the same format as `results/grn_lasso.pt`.

### Slide figures

`python docs/figures/make_figures.py` (add `--variant total` for the total-count
fits used in the report) redraws the slide figures from the fitted models and
prints the numbers quoted in `docs/figures/captions.md`;
`python docs/figures/sigma_diagnostics.py` draws the sigma-factor diagnostics
(`docs/figures/total/fig12*`–`fig14c`);
`python docs/figures/make_schematic.py` draws the activity-matrix schematic.

### Comparison notebook

Start Jupyter from the repository root, open `notebooks/comparison.ipynb`, and
run its cells in order. The notebook expects these local files:

```text
data/adata_filt.h5ad
data/tf_list.txt
data/tf_network.csv
data/ecoli_k12_refseq_features.txt.gz
results/deseq2.csv
results/grn_lasso.pt
results/grn_tf_only.pt
results/grn_tf_only_wald.pt
results/grn_sigma.pt
results/holdout/grn_{null,tf_only,sigma}_ho.pt
```

### Evaluation

Candidate edges are all TF-gene pairs except self-regulatory pairs.
The reference is read from `data/tf_network.csv`. AUPRC (average precision)
and AUROC rank candidate pairs by absolute weight; sign accuracy separately
compares the sign of known reference edges with the model weights.
