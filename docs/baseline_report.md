# GRN model: first baseline report

Zhilei Bei · 2026-11-20

## Summary

The model from our proposal is now implemented, fitted to the TF-knockdown cells, and scored against RegulonDB. It does not beat the DESeq2 baseline yet: DESeq2 finds known edges about five times better (AUPRC 0.047, versus 0.0095 for our TF-only version and 0.0080 for the full sigma + TF version).

Two problems explain most of the gap:

- **The edge ranking is dominated by noise.** The model estimates an effect for every TF–gene pair with no penalty for small, uncertain effects. Low-expression genes get large but unreliable effects, and these crowd the top of the ranking. DESeq2 avoids this because its list only contains statistically significant pairs.
- **The sigma part overfits.** Each cell gets its own sigma-factor mix. That makes the model fit the training cells better, but it predicts unseen cells worse than a model with no TF or sigma terms at all.

Both look fixable, and the last sections list what to try. The code, data and evaluation are all in place, so each idea can be tested quickly: a full fit takes 10–15 minutes on a single GPU.

## Update, 2026-11-22: rspr restored, and TF-only with a significance test beats DESeq2

Two changes since the first version of this report. The sections after this one describe the original baseline (git tag `baseline-v0`); its numbers changed by less than 0.001 AUPRC with the refit.

**1. rspr's cells were missing because of a naming mismatch.** The screen labels the 55 rspR knockdown cells with the gene's old name, `ydfh`. RegulonDB and the gene matrix call it `rspr`, so data preparation filtered those cells out. `data_preparation.ipynb` now relabels them, and `adata_filt.h5ad` has 10,209 cells instead of 10,154 (the README shows how to rebuild an older copy). All five models were refit. The TF-only model now finds rspR repressing its two known targets, rspA and rspB (z = −6.3 and −8.0), and nothing else.

**2. Ranking by uncertainty closes the gap with DESeq2.** Explanation 1 below (effects ranked without regard to how certain they are) turned out to be the whole story for the TF-only model. In that model each gene is a separate negative binomial regression, the same one DESeq2 fits, so each effect's standard error follows directly from the fit (the Wald test DESeq2 uses). `src/uncertainty.py` computes it from a saved checkpoint, without refitting, and adjusts p-values with Benjamini–Hochberg within each TF. Nothing was tuned on RegulonDB.

| Model | Pairs scored | AUPRC | AUROC | Precision, top 5,000 | Recall, top 5,000 | Correct direction, top 5,000 |
| --- | --- | --- | --- | --- | --- | --- |
| DESeq2 | 9,230 | 0.047 | 0.577 | 9.3% | 12.9% | 86.3% |
| TF-only, ranked by effect size | 731,910 | 0.0095 | 0.633 | 2.2% | 3.1% | 91.0% |
| **TF-only, ranked by \|effect ÷ standard error\|** | 731,538 | **0.059** | 0.630 | **11.6%** | **16.0%** | 88.6% |
| TF-only, effect where adjusted p < 0.05 | 8,266 | 0.053 | 0.584 | 10.8% | 14.9% | 89.7% |
| Sigma + TF, ranked by effect size | 731,910 | 0.0079 | 0.594 | 1.7% | 2.4% | 90.7% |

- The average per-TF AP rises from 0.031 (effect size) to 0.213, against 0.174 for DESeq2.
- Our test and DESeq2's call 8,266 and 9,230 pairs significant, 5,360 of them in common, and agree on direction for 99.9% of those. 7.7% of our significant pairs are known edges, against 6.4% of DESeq2's. Exactly how `deseq2.csv` was produced is not recorded in the repo, so the source of the difference is not pinned down.
- Dispersion is still estimated on control cells only. If knockdown cells vary more, the p-values are too optimistic, so the adjusted p-values are best read as a ranking rather than a calibrated false discovery rate.
- Held-out fit error per data point (null / TF-only / Sigma + TF): 1.456 / 1.460 / 2.226. The held-out test still estimates dispersion and size factors from all control cells, held-out ones included; fixing that is next.

**Next:** the same uncertainty ranking for the Sigma + TF model. Its genes are coupled through each cell's sigma shares, so the standard error needs either the curvature with those shares held fixed or refits on resampled cells.

## Setup

**Data.** We fit on `adata_filt.h5ad`, the prepared subset of the Perturb-seq data: 10,154 cells × 3,936 genes.

- It holds 9,372 knockdown cells covering 185 of the 186 TFs in `data/tf_list.txt`, plus 782 non-targeting control cells.
- Cells per TF range from 4 to 132, median 48.
- ~~One TF, `rspr`, has no knockdown cells at all.~~ Corrected in the update above: its 55 cells were filtered out by a naming mismatch, and are now included.
- The cells come from **two CRISPRi strains**, DE122 (6,501 cells) and LCE75 (3,653 cells). Every TF has cells from both, but the LCE75 share per TF varies from 10% to 62%.
- The `.h5ad` files are too large for Git. Put your copy of `adata_filt.h5ad` in `data/`; the `.gitignore` already excludes it. `adata_all.h5ad` is only needed to rerun the data preparation notebook.

**Cleaning choices.**

- Two genes are artificial parts of the CRISPRi system, not *E. coli* genes: `dcas9` and `tetr`. They are left out of the model.
- 351 cells carry a flag for a mutated guide cassette. We checked whether these cells knock down their target less well. They don't (average log2 fold change −1.65 vs −1.72 for unflagged cells), so they stay in.
- In each knockdown cell, the knocked-down TF's own gene is left out of the fit. CRISPRi sets its level directly, so it says nothing about the network.

**Environment.** Python 3.10 or newer with numpy, pandas, scipy, scikit-learn, scanpy, anndata, h5py, PyTorch, matplotlib, tqdm and Jupyter. For example:

```bash
conda create -n sb200 -c conda-forge python=3.11 pytorch numpy pandas scipy scikit-learn \
    scanpy anndata h5py matplotlib tqdm jupyterlab ipykernel
```

A GPU is strongly recommended. The code falls back to the CPU if none is found, but full fits will be much slower.

**Paths.** The notebooks no longer use a hard-coded project folder. They find the repo root automatically, so they run unchanged on anyone's machine.

## The model as implemented

The code implements the proposal's equation as written, plus one small addition for the two strains. The expected read count of gene g in cell i is:

$$
\mu_{ig} = s_i \cdot \Big(\sum_k W_{ik} P_{kg}\Big) \cdot \exp\Big(\sum_j A_{ij} G_{jg}\Big) \cdot \exp(\beta_{b(i),g})
$$

In words, a gene's expression in a cell is the product of four things:

1. **Sequencing depth, s.** How many reads the cell got overall. It is calculated once from the data and not learned.
2. **Sigma-factor programs, W × P.** There are 7 sigma factors (RpoD, RpoS, RpoN, RpoH, RpoE, FliA, FecI). W says how a cell splits its RNA polymerase among them; each cell's shares add up to 1. P says how strongly each sigma factor drives each gene. Both are non-negative.
3. **TF effects, exp(A × G).** G is the signed effect of TF j on gene g; each TF's effects are scaled to a total length of 1. A is how active each TF is.
4. **Strain offset, β (our addition).** One adjustment per gene for LCE75 cells relative to DE122. Without it, strain differences would leak into the sigma or TF terms.

**How TF activity A is set.** If A were free in every cell, the model could not tell which column belongs to which TF. So A follows the experiment: TF j has a learned activity aⱼ in every cell, and that activity drops to 0 in cells where j is knocked down. Comparing knockdown cells with the rest is what reveals G.

**What the model outputs.** For each TF–gene pair we report aⱼ × Gⱼg: how much the gene's (log) expression falls when the TF is knocked down. Positive means the TF activates the gene, negative means it represses it. This is the same sign convention the evaluation code expects.

**The noise model.** Counts follow a negative binomial distribution, as in the proposal. Each gene has its own noise level (dispersion), estimated once from the control cells in the style of DESeq2.

**The sigma prior.** As proposed, RegulonDB's known sigma-factor targets (2,266 sigma–gene pairs, `data/sigma_factor_program.csv`) pull each known target's loadings toward its sigma factor. Only 48% of genes have any known sigma factor, so the other half are not guided.

**Three versions are fitted, from the same code:**

| Version | Sigma part | TF part | Purpose |
| --- | --- | --- | --- |
| Sigma + TF | 7 sigma factors | yes | the proposed model |
| TF-only | 1 shared baseline per gene | yes | the comparison the proposal asks for |
| Null | 1 shared baseline per gene | no | a floor: what fit looks like with no regulation at all |

TF-only is exactly the full model with one sigma component instead of seven, so the two differ only in the sigma part.

## How the model is fitted

The model is fitted by gradient descent on one GPU, minimizing the negative binomial fit error plus the sigma prior. A few quantities are fixed beforehand so the optimizer has less to untangle.

**Fixed before fitting.**

- **Sequencing depth (s).** DESeq2's "median of ratios" method: each cell is compared with an average control cell, gene by gene, and the median ratio is its depth. We use the variant that tolerates zero counts, because 56% of entries are zero. Depths range about 100-fold across cells.
- **Noise level per gene (dispersion).** Estimated on the 782 control cells only, so real knockdown effects don't get counted as noise. Each gene's estimate is pulled toward a smooth trend over expression level, as DESeq2 does. This steadies the many low-count genes. The trend comes out as dispersion = 0.076 + 0.214 / mean.

**The constraints.** As the proposal states them, enforced directly. After every gradient step, each parameter is pushed back into its allowed range:

- each cell's sigma shares (W) are moved to the nearest valid split (non-negative, adding to 1);
- negative sigma loadings (P) are set to 0, so exact zeros are allowed;
- negative TF activities (a) are set to 0;
- each TF's effect vector (G) is rescaled to length 1.

**Training schedule.**

1. Fit the sigma part alone first (TF activity held at 0), until it stops improving.
2. Switch on the TF part and fit everything together.
3. Whenever progress stalls, halve the step size. Stop after five halvings.

A full fit takes 5–15 minutes on one GPU. The sigma prior's weight is set once so that it starts at about 10% of the fit error. It was not tuned on RegulonDB, because tuning on the answer key would inflate the reported scores.

**Held-out test.** To check that the model predicts new cells, each version is refitted with 20% of every perturbation's cells hidden. For a hidden cell, the sigma model first needs that cell's own sigma shares (W). We estimate them from half of the cell's genes and score the prediction on the other half, so the score never sees genes that helped set W.

## Problems found while building, and the fixes

Six problems came up while getting the fit to work. All are fixed. None of the fixes changes the model itself: each is either a bug or a change to how the optimizer moves. `tests/check_model.py` now guards against the worst of them coming back.

| Problem | What we saw | Fix |
| --- | --- | --- |
| Wrong sign in the plan for the exported effects | Activators would have been scored as repressors | Export aⱼ × Gⱼg (positive = activation); checked against DESeq2 signs |
| Crash when a sigma loading hit exactly 0 | The prior took the log of every loading, and log(0) broke the gradient | Take logs only on known sigma–target pairs, which are kept slightly above 0 |
| Sigma loadings on very different scales | Gene averages span 0.001 to 1,000 reads, so a single step size fit none of them | Each gene's loadings are stored divided by that gene's control average; P ≥ 0 and the zeros are unaffected |
| Fits stopped too early | One small, noisy step looked like convergence | Halve the step size whenever progress stalls; stop after five halvings |
| Joint fit got worse instead of better (1) | Every TF adds a constant aⱼ × Gⱼg to every cell, and the sigma loadings had to keep cancelling it | Fold that constant into the sigma loadings; the set of models is identical |
| Joint fit got worse instead of better (2) | After the sigma-only stage, restarting the optimizer at full step size knocked the sigma part off its solution | One optimizer for the whole fit; each part keeps its reduced step size |

The last two problems are why an earlier draft of these results showed the sigma model fitting worse than having no model at all. Both are now fixed. In the final fits the sigma model has the best training fit of the three versions.

## Results

DESeq2 is still the best at finding known edges, by every ranking measure except AUROC. Our two models get the direction of an edge right (activation vs repression) about as often as DESeq2 does, or more often.

**Finding known RegulonDB edges** (3,621 known edges among 731,910 TF–gene pairs):

| Model | AUPRC | AUROC | Precision, top 5,000 | Recall, top 5,000 | Correct direction, top 5,000 |
| --- | --- | --- | --- | --- | --- |
| DESeq2 | **0.047** | 0.577 | **9.3%** | **12.9%** | 86.3% |
| LASSO | 0.014 | 0.563 | 4.4% | 6.1% | 81.7% |
| TF-only (ours) | 0.0095 | **0.635** | 2.2% | 3.0% | **90.0%** |
| Sigma + TF (ours) | 0.0080 | 0.591 | 1.7% | 2.4% | 89.5% |
| Random guess | 0.0049 | 0.500 | 0.5% | 0.7% | — |

How to read the columns:

- **AUPRC**: rank every TF–gene pair by effect size and ask how well the known edges rise to the top. A random ranking scores 0.0049, because only 0.49% of pairs are known edges.
- **AUROC**: the same ranking summarized another way; 0.5 is random.
- **Precision / recall, top 5,000**: of each model's 5,000 strongest pairs, the share that are known edges, and the share of all known edges they capture.
- **Correct direction**: among known edges in the top 5,000, how often the predicted activation or repression matches RegulonDB.

**Predicting unseen cells** (average fit error per data point on the held-out cells; lower is better):

| Model | Training cells | Held-out cells |
| --- | --- | --- |
| Null (no TF or sigma terms) | 1.452 | **1.459** |
| TF-only | 1.430 | 1.462 |
| Sigma + TF | **1.364** | 2.301 |

The sigma model fits the cells it was trained on best by a clear margin, but predicts held-out cells worst. TF-only is also no better than the null on held-out cells. Both are signs of overfitting, discussed in the next section.

**Other checks.**

- **TF-only reproduces DESeq2.** On DESeq2's 9,230 significant pairs, our TF-only effects correlate with DESeq2's fold changes at r = 0.977, with the same sign 97% of the time. This confirms the data handling and code are right.
- **Per TF, the sigma model helps 50 TFs and hurts 135.** It loses most for FrlR, LacI and RacR, and gains most for GntR and NikR.
- **CRISPRi side effects on neighboring genes don't show up.** Knocking down a gene also silences genes downstream of it in the same operon. None of any model's 100 strongest new (non-RegulonDB) edges is such a neighbor, judged by gene position on the genome.

All numbers come from `notebooks/comparison.ipynb`, which is saved with its outputs.

## Why performance is low

Three explanations fit the evidence. The first two are about our models; the third limits every model, DESeq2 included.

### 1. Effects are ranked without regard to how certain they are

TF-only is close to running DESeq2 on single cells, and its effects nearly match DESeq2's. The difference is what gets ranked. DESeq2's list keeps only pairs that pass a significance test, so noisy pairs never enter the ranking. Our models report an effect for all 731,910 pairs, and many of the largest are low-expression genes, where a handful of reads swings the estimate.

Evidence:

- **Better fit gave a worse ranking.** An early TF-only run that stopped partway scored AUPRC 0.026; the fully fitted model scores 0.0095.
- **Effects grew everywhere.** Each TF's total effect size (a) reached a median of 32 across all genes. That is far more than a few real targets need: small noise on thousands of genes adds up.
- **No gain on new cells.** On held-out cells TF-only is no better than the null model, which is what fitting noise looks like.

### 2. The sigma part works as a free per-cell dial, not as sigma-factor biology

FecI, with only 5 known targets, takes 65% of the sigma share in a typical cell. Average share of RNA polymerase (W) per sigma factor in the Sigma + TF model, over all 10,154 cells (an equal split would be 14% each):

| Sigma factor | Known targets | Average share of W |
| --- | --- | --- |
| **FecI** | 5 | **65%** |
| RpoD | 1,500 | 7% |
| RpoE | 120 | 7% |
| RpoN | 132 | 6% |
| FliA | 67 | 6% |
| RpoH | 130 | 4% |
| RpoS | 312 | 4% |

- **One near-empty component takes most of the share.** FecI takes 53–73% of each cell's share, more in knockdown cells and in the LCE75 strain. Moving share onto a component that drives almost nothing turns every other gene down, so it acts as an extra volume dial per cell.
- **Components drift away from their RegulonDB programs.** RpoH ends up driving 761 genes, 683 of which have no known RpoH promoter. The prior only reaches the 48% of genes with a known sigma factor.
- **Per-cell shares fit noise.** W adds about 60,000 free numbers (6 per cell). For training cells, shares estimated from half the genes predict the other half much worse than shares fitted on all genes (fit error 1.62 vs 1.30).
- **TF effects can leak into W.** Knockdown cells can shift their own sigma shares, so part of a TF's real effect may land in W instead of G. That fits the sigma model scoring worse than TF-only on 135 of 186 TFs.

### 3. The answer key and the knockdowns limit every model

- **RegulonDB is incomplete** at the confidence levels we use (confirmed and strong). Several of DESeq2's top "false positives" are well-documented regulation, such as NsrR→hmp, Zur→zinT and ExuR→uxaCAB. All precision numbers are therefore underestimates.
- **Some knockdowns are weak.** 17% of TFs show little drop in their own mRNA, and 100 of the 186 TFs are expressed too low to check. A TF that isn't really knocked down can't reveal its targets.
- **Few cells for some TFs.** Cells per TF range from 4 to 132, and effects from a handful of cells are noisy in any model.

## What to try next

Start with the ranking problem: it is the cheapest to test and probably the largest effect. Then constrain the sigma shares. Several options change the model in the proposal, so they need a joint decision.

**A. Rank edges by how certain they are (explanation 1)**

1. **Rank by effect ÷ uncertainty instead of effect size.** Estimate how uncertain each effect is, either from the shape of the fit or by refitting on random subsets of cells. Then rank by the ratio, as DESeq2's significance test does. No change to the model or the fits; probably a day of work.
2. **Shrink small, uncertain effects toward zero.** Add a mild penalty that pulls each effect toward 0 unless the data clearly support it, as DESeq2 does for its fold changes. Low-count genes stop dominating the top of the list. One fixed setting; small change to the model.
3. **Make G sparse (a lasso penalty).** Push most TF–gene effects to exactly zero, so each TF keeps a short list of targets. This matches how real regulons look. It needs a penalty strength. Choose it by *stability selection*: refit on many random halves of the cells and keep edges that are picked consistently. That avoids tuning on RegulonDB.

**B. Stop the sigma part from acting as a per-cell dial (explanation 2)**

4. **One sigma mix per perturbation, not per cell.** All cells with the same knockdown share one W, and controls share another. This matches the proposal's motivation (a knockdown shifts how polymerase is shared) and cuts W from about 60,000 free numbers to about 1,100.
5. **Pull each cell's shares toward its group's average.** A softer version of 4: cells may differ, but pay a penalty for it.
6. **Remove the empty-component trick.** Fix each sigma factor's total loading, or merge tiny programs like FecI (5 genes) into an "other" component. Then moving share onto a component can't act as a volume dial.
7. **Fix more sigma parameters.** This is the proposal's own fallback: set a gene's loading to exactly 0 for every sigma factor RegulonDB does not annotate for it. Needs care, because the annotation is incomplete.

**C. Data and evaluation**

8. **Report per-TF results, and flag TFs whose knockdown we can verify.** The proposal promised per-TF summaries. Scoring only verified knockdowns separates model problems from experiment problems.
9. **Try the targeted TF screen.** The lab's 147-TF screen has about 200 cells per TF, versus a median of 48 here. Same code, more signal per TF.
10. **Add RegulonDB's weak-evidence edges as a second answer key**, to see whether our "false positives" are known biology at lower confidence.

**Suggested order:** 1 → 2 → 4 → 3 → 6/7. After each step, rerun the comparison notebook and the held-out test. A change counts as an improvement only if the held-out fit gets no worse and AUPRC rises for both versions.

## Appendix: what changed in the repo, and how to rerun

`src/evaluate.py` and `src/regulondb.py` are unchanged.

| File | Status | What it does |
| --- | --- | --- |
| `src/data.py` | rewritten (was a stub) | Loads counts, computes sequencing depth, records which TF each cell knocks down, and marks genes left out of the fit |
| `src/dispersion.py` | new | Estimates each gene's noise level from the control cells, DESeq2-style |
| `src/model.py` | rewritten (was a stub) | The model: equation, constraints, sigma prior, and export of TF–gene effects |
| `src/train.py` | rewritten (was a stub) | Fitting, the held-out test, and saving results; run from the command line |
| `src/operons.py` | new | Finds downstream neighbor genes, for the CRISPRi side-effect check |
| `tests/check_model.py` | new | Quick checks of the code (about 1 minute) |
| `notebooks/comparison.ipynb` | extended | Loads both new models and adds held-out, per-TF, neighbor-gene and sigma sections; saved with outputs |
| `notebooks/data_preparation.ipynb` | small fix | Finds the repo folder automatically; its raw-data folder (`WORKSPACE_ROOT`) is still a fixed path to edit for your machine |
| `data/ecoli_k12_refseq_features.txt.gz` | new | Gene positions on the genome (public NCBI RefSeq file) |
| `results/grn_tf_only.pt`, `results/grn_sigma.pt` | new | Fitted models used in the comparison |
| `results/holdout/*.pt` | new | Null, TF-only and Sigma + TF fits with 20% of cells held out |
| `docs/baseline_plan.md` | new | The implementation plan agreed before coding |

**To rerun everything**, from the repo folder with `data/adata_filt.h5ad` in place and your environment active (about 30 minutes in total on one GPU if the five fits run in parallel):

```bash
python tests/check_model.py

python src/train.py --model tf_only --out results/grn_tf_only.pt --steps2 20000
python src/train.py --model sigma   --out results/grn_sigma.pt --steps1 5000 --steps2 20000

python src/train.py --model null    --out results/holdout/grn_null_ho.pt    --holdout 0.2 --steps2 20000
python src/train.py --model tf_only --out results/holdout/grn_tf_only_ho.pt --holdout 0.2 --steps2 20000
python src/train.py --model sigma   --out results/holdout/grn_sigma_ho.pt   --holdout 0.2 --steps1 5000 --steps2 20000

jupyter nbconvert --to notebook --execute --inplace notebooks/comparison.ipynb
```

Run `python src/train.py --help` for all options, including `--device` to choose the GPU or CPU and `--no_batch_offset` to switch off the strain adjustment.
