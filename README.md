# Inferring Transcriptional Regulatory Network from Perturbation Data

This repository contains the prepared inputs, model code, and evaluation
notebooks for developing and comparing gene regulatory network models
from E.coli Perturb-seq data. 

## Repository contents

- `src/`: GRN model, training, RegulonDB, and evaluation code.
- `data/`: prepared TF-gene, sigma factor-gene networks, TF list, and local AnnData
  datasets. The large `.h5ad` files are excluded from Git.
- `results/`: DESeq2 and GRN_lasso model results used for comparisons.
- `notebooks/data_preparation.ipynb`: preparation workflow for the analysis
  inputs by Yutong.
- `notebooks/comparison.ipynb`: loads model weights, calculates summary
  statistics, and plots precision–recall and ROC curves.

## Environment

Use Python 3.10 or newer. Install the packages needed by the source modules
and notebooks in your environment:

```bash
python -m pip install numpy pandas scipy scikit-learn scanpy torch matplotlib jupyterlab
```

Start Jupyter from the repository root, open `notebooks/comparison.ipynb`, and
run its cells in order. The notebook expects these local files:

```text
data/adata_filt.h5ad
data/tf_list.txt
data/tf_network.csv
results/deseq2.csv
results/grn_lasso.pt
```

## Evaluation

Candidate edges are all TF-gene pairs except self-regulatory pairs.
The reference is read from `data/tf_network.csv`. AUPRC (average precision)
and AUROC rank candidate pairs by absolute weight; sign accuracy separately
compares the sign of known reference edges with the model weights.