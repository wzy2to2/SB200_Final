# Pathway pilot and sigma-factor knockdowns (exploratory, not in the report)

These fits use knockdowns outside the 186-TF dataset, taken from the full screen (`data/adata_all.h5ad`):
24 regulators of stress pathways and sigma factors (`intermediates.txt`) and the seven sigma factors
(`sigma_factors.txt`). The report does not use them: their responses mix direct and indirect effects, so they
are not clean proxies for pathways or sigma-factor programs.

## How the data subsets and fits were made

From the repository root, with `PILOT=results/pathway_pilot`:

```python
# keep the knockdowns in a list plus the non-targeting controls
import anndata as ad
regs = open("results/pathway_pilot/intermediates.txt").read().split()   # or sigma_factors.txt
a = ad.read_h5ad("data/adata_all.h5ad", backed="r")
t = a.obs["target"].astype(str)
sub = a[t.isin(regs + ["nontargeting"]).to_numpy()].to_memory()
sub.obs["target"] = sub.obs["target"].astype(str).astype("category")
sub.write_h5ad("adata_intermediates.h5ad")                              # or adata_sigma_kd.h5ad
```

```bash
# total-count fits (the *_total files); the fits without "_total" used median-of-ratios size factors
python src/train.py --model tf_only --size_factor total --adata adata_intermediates.h5ad \
    --regulators $PILOT/intermediates.txt --out $PILOT/grn_intermediates_total.pt --steps2 20000
python src/uncertainty.py $PILOT/grn_intermediates_total.pt --regulators $PILOT/intermediates.txt \
    --adata adata_intermediates.h5ad
python src/shrinkage.py $PILOT/grn_intermediates_total.pt
python src/train.py --model tf_only --size_factor total --adata adata_sigma_kd.h5ad \
    --regulators $PILOT/sigma_factors.txt --out $PILOT/grn_sigma_kd_total.pt --steps2 20000
python src/uncertainty.py $PILOT/grn_sigma_kd_total.pt --regulators $PILOT/sigma_factors.txt \
    --adata adata_sigma_kd.h5ad

# how much of each broad response the pathway signatures explain (cross-fitted weighted lasso)
python src/pathway_decomposition.py results/grn_tf_only_total.pt $PILOT/grn_intermediates_total.pt \
    --tfs racr iscr metj pdhr fis crp fur hns ihfa lrp --out $PILOT/decomposition_total.csv

# all sigma-model diagnostics, including those that use these fits (fig12c, fig14a, fig14b, fig14d)
python docs/figures/sigma_diagnostics_full.py
```

`sigma_diagnostics_numbers.txt` holds the numbers that script printed.
