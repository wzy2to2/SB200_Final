# Plan: first working baseline for the proposal's sigma + TF negative binomial GRN model

## Context
[data.py](src/data.py), [model.py](src/model.py) and [train.py](src/train.py) are still empty stubs. Implement the
proposal's model **as written** and fit it on `data/adata_filt.h5ad` (10,154 cells × 3,936 genes):

```
X_ig ~ NB(μ_ig, α_g),   μ_ig = s_i · (Σ_k W_ik P_kg) · exp(Σ_j A_ij G_jg) · exp(β_{b(i),g})   ← β: addition, see below
min  NLL + λ_σ · L_prior(P),   L_prior = − Σ_k Σ_{g∈S_k} log( P_kg / Σ_k' P_k'g )
s.t. W ≥ 0, Σ_k W_ik = 1;  P ≥ 0;  A ≥ 0;  ‖G_j‖₂ = 1
```

Fit the full model and the TF-only comparison model, and score both in [comparison.ipynb](notebooks/comparison.ipynb)
against DESeq2 (AUPRC 0.047, P@5k 0.093) and LASSO.

## Decisions (✔ = confirmed by the user)
- ✔ **Follow the proposal's parameterization and constraints directly.** Optimize W, P, A and G as themselves and enforce
  each constraint by projecting after every step. No reparameterization.
- ✔ **A is tied to the experiment:** A_ij = a_j · (1 − κ_j · 𝟙[clone i knocks down TF j]), with a_j ≥ 0 and κ_j ∈ [0, 1].
  The free a_j keeps the effect size from being capped at 1. Only the product a_j·κ_j is identified from the data
  (a_j·Σ_j G_jg is a per-gene constant that P absorbs), so fix κ_j = 1 for the baseline. That means a knockdown removes
  activity a_j, and A ≥ 0 means a_j ≥ 0.
- ✔ **α_g is estimated on the controls, DESeq2-style:** gene-wise MLE, then a parametric trend, then MAP shrinkage. It's
  held fixed while fitting.
- ✔ **Both models in the first pass.**
- **TF-only model** = the same model with **K = 1**: W ≡ 1, P_1g is the gene baseline, and there's no sigma prior. It's
  exactly nested in the full model and uses an identical pipeline.
- **s_i is fixed, not learned:** poscounts median-of-ratios against a control reference profile. This removes the s–P
  scale ambiguity.
- **Exported for evaluation:** W_eval[g, j] = a_j · G_jg (genes × TFs). Knocking down j changes log μ_g by −a_j·G_jg,
  so a positive weight means activation, matching evaluate.py. Saved in the LASSO checkpoint format.
- **Hyperparameters:** λ_σ is fixed for the baseline and checked with a sigma-assignment diagnostic. It is not tuned on
  RegulonDB. How to select hyperparameters (e.g. stability selection) is deferred.

## Additions beyond the proposal (each behind a flag)
- **Strain offset β_bg** (on by default; `--no_batch_offset` turns it off). b(i) is clone i's strain. β_DE122,g = 0 is
  the reference and β_LCE75,g is learned (3,936 parameters).
  - It enters **only** log μ: log μ_ig = log s_i + log(WP + ε)_ig + (AG)_ig + β_{b(i),g}. It is not used in the prior,
    the constraints or the exported W.
  - Why: the two strains differ in background and dCas9 strength (LCE75 is about 1.2× stronger). Without β, strain
    differences get pushed into W (7 dimensions) or leak into G, because the LCE75 fraction per TF ranges from 10% to 62%
    (36% overall), and 6 TFs are below 20% or above 80%.
  - The `--no_batch_offset` run doubles as a check of whether strain matters.
- Gene and cell exclusions: drop `dcas9` and `tetr` (engineered genes) from the likelihood and the size factors, and drop
  the 351 cells with `cassette_mutation_flag` if their own-gene knockdown is weaker.

## Optimization: projected gradient
Run Adam on all parameters, full batch on one GPU (dense counts ≈ 160 MB). After every step, project:

| Parameter | Projection |
|---|---|
| W (N × K) | each row onto the probability simplex (Duchi et al. 2008, sort-based, O(K log K)) |
| P (K × genes) | P ← max(P, 0); exact zeros allowed. Pairs inside the prior (g ∈ S_k) get P ≥ ε so −log stays finite |
| a (R) | a ← max(a, 0) |
| G (R × genes) | G_j ← G_j / ‖G_j‖₂ (well defined while G_j ≠ 0) |

- Compute the mean as log μ = log s_i + log(W P + ε) + (A G)_ig [+ β]. The ε guards genes whose loadings are all 0.
- The prior is used exactly as written, with Σ_k' over sigma factors.
- Zeros in P: entries projected to 0 have zero gradient while the likelihood pushes them further negative. Adam's moment
  estimates can carry stale momentum across the boundary, so reset Adam's state for those entries, or check against
  plain projected SGD on a subset.
- Initialization:
  - W = 1/K.
  - P_kg = control mean_g × share_kg, where the share is uniform over sigma factors known for g, ε for the others, and
    uniform for genes with no known sigma.
  - G_j = small random unit vector; a_j = 0.1.
- Schedule:
  - Full model: stage 1 fits W and P only (a = 0), about 500 steps. Stage 2 fits everything jointly, about 2,000 steps,
    with a lower learning rate on P.
  - TF-only: a single stage.
  - Stop when the relative change in loss is < 1e-6. Log the NLL, the prior, the gradient norm and the fraction of P
    entries at exactly 0.
- λ_σ: set so the prior is about 10% of the initial NLL. The NLL is a sum over ~10k cells, so λ_σ ≈ 1 would have no effect.

## Concerns to track (in addition to rspr, cells per TF, incomplete reference, polar effects)
1. **Fixed per-TF effects on the log scale act like single-cell DESeq2.** The TF-only model should land near DESeq2's
   AUPRC; if it's far below, the pipeline has a bug. Any gain has to come from the sigma term.
2. **Per-cell W can absorb real TF effects** on sigma-program genes. Diagnostic: AP per TF, full vs TF-only.
3. **Weak or unverifiable knockdowns:** 17% of TFs have own-mRNA log2FC > −0.3, and 100/186 TFs have < 0.5 CP10k in
   controls. Report which TFs have a verified knockdown.
4. **No sparsity prior on G** (none in the proposal). Low-count genes can get noisy large |G|, which may hurt ranking. Add
   one only if diagnostics show it.
5. The proposal's per-TF summary metrics aren't in [evaluate.py](src/evaluate.py) yet, and its dataset numbers
   (213,188 × 4,725) are out of date.
6. Out of scope: the lab's targeted TF screen, `250516_tf_crispri_preprocessed.h5ad` (147 TFs, ~202 colonies per TF).

## Implementation

### Step 0: save this plan to the project as `docs/baseline_plan.md`.

### [src/data.py](src/data.py): `GRNData`
- Fields: `counts` (dense float32), `log_s`, `pert` (TF index, or −1 for controls), `batch`, `gene_names`,
  `regulator_names`, `tf_gene_idx`, `exclude` (bool per gene).
- `from_anndata(adata, regulator_names, perturbation_key="target", control="nontargeting", layer="reads",
  exclude=("dcas9","tetr"), drop_flagged=True)`.
- `batch(idx)` returns `(x, log_s, keep, pert, batch)`. `keep` is False for the clone's own knocked-down gene and for
  excluded genes, and is built on the fly.
- `size_factors(...)`: poscounts median-of-ratios against a geometric-mean reference from the controls.

### `src/dispersion.py` (new)
- `estimate_dispersion(counts, log_s, batch, is_control)` in torch, vectorized over genes:
  gene-wise NB MLE with an offset, then the trend a0 + a1/μ̄ fit by gamma-family iterations, then a MAP with a
  log-normal prior around the trend. Returns α and the diagnostics.

### [src/model.py](src/model.py): `GRN(nn.Module)`
- Parameters: `W` (N × K), `P` (K × genes), `a` (R), `G` (R × genes), optional `beta` (B × genes). `log_alpha` is a
  fixed buffer. `sigma_sets` is a K × genes bool built from `data/sigma_factor_program.csv`.
- `K=1, sigma_sets=None` gives the TF-only model.
- `A(pert)`: equals a_j for TFs that aren't knocked down and 0 for the knocked-down TF (κ = 1).
- `log_mu(...)`, `nll(x, log_mu, keep)` (NB written in log μ, θ = 1/α), `prior_P()`, and `project_()` (all projections
  in the table above, in place).
- `export_W()` returns (a ⊙ G)ᵀ with shape genes × TFs. (An earlier draft had a minus sign here, which was wrong.)

### [src/train.py](src/train.py)
- `fit(model, data, stages, device)` runs Adam steps, each followed by `model.project_()`.
- `save_checkpoint(...)` uses the LASSO format: `state_dict['W']` = export_W(), plus `gene_names`, `regulator_names`,
  `a`, `G` and the config.
- CLI: `python src/train.py --model {sigma,tf_only,null} --out results/grn_<name>.pt --seed 0 [--holdout 0.2] [--no_batch_offset]`.
  Adam step size is halved whenever the loss plateaus (< 1e-5 relative over 100 steps), and a stage stops after 5 halvings.

### Reuse
- [regulondb.edge_matrix](src/regulondb.py) and every metric in [evaluate.py](src/evaluate.py), unchanged.
- The loading pattern in comparison.ipynb cell 7.
- `data/sigma_factor_program.csv` (K = 7 sigma factors).
- RefSeq features (`data/ecoli_k12_refseq_features.txt.gz`, from NCBI assembly GCF_000005845.2) for an operon proxy:
  same strand, intergenic gap < 40 bp.

### [notebooks/comparison.ipynb](notebooks/comparison.ipynb)
- Load `grn_sigma.pt` and `grn_tf_only.pt` and add them to `model_weights`. The candidate space and reference stay
  unchanged.
- New cells:
  - AP per TF, full vs TF-only.
  - Polar-effect fraction among each model's top 100 new edges.
  - Sigma diagnostics: argmax-k agreement on S_k, the fraction of P entries at exactly 0, and the distribution of W by strain.

No new packages are needed beyond those in the README.

## Verification
1. **Unit checks** on a 200-cell × 300-gene subset:
   - The NB NLL matches `scipy.stats.nbinom.logpmf`.
   - After `project_()`, rows of W sum to 1 and are ≥ 0, P ≥ 0, a ≥ 0, and ‖G_j‖ = 1.
   - `keep` masks exactly the knocked-down TF gene plus dcas9 and tetr.
   - `export_W` has shape (3,936, 186) in tf_list order.
2. **Dispersion:** plot MLE, trend and MAP against the mean.
3. **Fit:**
   - The loss decreases.
   - The constraints hold at every logged step.
   - Held-out NLL: full ≤ TF-only, both below a no-TF null.
4. **Pipeline sanity:**
   - The TF-only export correlates with DESeq2's −log2FC on DESeq2's significant pairs.
   - TF-only AUPRC is around 0.047.
   - rspr's column ≈ 0.
5. **Run** `jupyter nbconvert --execute comparison.ipynb` into the scratchpad. Report the full metrics table (DESeq2,
   LASSO, TF-only, full), the per-TF AP comparison and the polar-effect fraction.
