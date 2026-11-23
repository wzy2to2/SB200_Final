# Inferring Transcriptional Regulatory Network from Perturbation Data

This repository contains the prepared inputs, model code, and evaluation
notebooks for developing and comparing gene regulatory network models
from E.coli Perturb-seq data. 

The current state of the sigma + TF negative binomial model, its results and
next steps are written up in [`docs/baseline_report.md`](docs/baseline_report.md).

## Repository contents

- `src/`: GRN model (`model.py`), data loading (`data.py`), dispersion
  estimation (`dispersion.py`), training (`train.py`), Wald uncertainty for the
  TF-only model (`uncertainty.py`), RegulonDB (`regulondb.py`), operon proxy
  (`operons.py`) and evaluation (`evaluate.py`) code.
- `data/`: prepared TF-gene, sigma factor-gene networks, TF list, E. coli gene
  coordinates, and local AnnData datasets. The large `.h5ad` files are excluded from Git.
- `results/`: DESeq2, GRN_lasso, and our fitted model results used for comparisons;
  `results/holdout/` holds fits with 20% of cells held out.
- `notebooks/data_preparation.ipynb`: preparation workflow for the analysis
  inputs by Yutong.
- `notebooks/comparison.ipynb`: loads model weights, calculates summary
  statistics, and plots precision–recall and ROC curves.
- `tests/check_model.py`: quick checks of the model code.
- `docs/`: implementation plan and baseline report.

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

`python src/train.py --help` lists all options. Each checkpoint stores the
TF–gene weights in `state_dict['W']` (genes × TFs, positive = activation),
the same format as `results/grn_lasso.pt`.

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
