# Inferring Transcriptional Regulatory Network from Perturbation Data

This repository contains the prepared inputs, model code, and evaluation
notebooks for developing and comparing gene regulatory network models
from E.coli Perturb-seq data. 

The current state of the sigma + TF negative binomial model, its results and
next steps are written up in [`docs/baseline_report.md`](docs/baseline_report.md).
The later variants and ablations, the bottlenecks and ranked next steps are in
[`docs/status_report.html`](docs/status_report.html). Cell-level TF activity
designs and the signed G prior are summarized, with run commands, in
[`docs/activity_prior_report.md`](docs/activity_prior_report.md).

## Repository contents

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
- `reproducibility/`: notebooks that redraw paper figures (`Fig3.ipynb` → `Fig3.png`,
  galR W and Wald z distributions with the ranks of its targets; `Fig4.ipynb` →
  `Fig4a.png`, `Fig4b.png`, the top-1,000 composition and attribution).
- `tests/check_model.py`: quick checks of the model code.
- `docs/`: implementation plan, baseline report, status report (all variants
  and results) and the working presentation draft (`presentation_draft.html`);
  `docs/figures/` holds slide figures, their captions (`captions.md`) and the
  scripts that draw them (`make_figures.py`, `make_schematic.py`).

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

## Fitting models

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

## Figures

`python docs/figures/make_figures.py` redraws the slide figures from the fitted
models and prints the numbers quoted in `docs/figures/captions.md`;
`python docs/figures/make_schematic.py` draws the activity-matrix schematic.

## Comparison notebook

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

## Evaluation

Candidate edges are all TF-gene pairs except self-regulatory pairs.
The reference is read from `data/tf_network.csv`. AUPRC (average precision)
and AUROC rank candidate pairs by absolute weight; sign accuracy separately
compares the sign of known reference edges with the model weights.
