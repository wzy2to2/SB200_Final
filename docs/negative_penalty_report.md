# Negative-edge penalty and sparsity on G and W

*2 December 2026.* This report covers the experiments run on 1 December 2026 on the `G_prior2` branch. They follow [`activity_prior_report.md`](activity_prior_report.md), which found that the signed G prior (a penalty on the *sign* of known RegulonDB edges) does not help on held-out edges. Here we add the other half of a network prior: a penalty that tells the model *not* to learn TF–gene pairs that RegulonDB does not list. As a control, we also try a plain sparsity (L1) penalty on every pair. The penalties are options of `src/train.py`. The driver, summary and diagnostic scripts, and all run outputs are in [`experiments/negative_penalty/`](../experiments/negative_penalty/).

The work went in three rounds:
1. The penalty on the TF loading matrix G. Both the negative-edge penalty and the L1 penalty failed, because of the unit-norm constraint on G.
2. The penalty moved to the edge weight W = aG. The plain L1 (a lasso on W) is the best result so far; the negative-edge penalty still shows no gain on a fair test.
3. The lasso on W combined with the signed G prior. The prior adds nothing on held-out edges.

## Summary

- **The negative-edge penalty does not improve held-out edges, on G or on W.** With the penalty on G, the best test AUPRC (Wald z) moves from 0.0733 to 0.0783, with no more top-1,000 hits (109 vs 105). With the penalty on W, it gets worse as λ grows (0.0762 at λ = 3, 0.0656 at λ = 100).
- **A penalty on G cannot shrink G.** Each row of G has unit norm, so a penalty can only move mass between genes:
  - the negative-edge penalty moves 98–99.9% of each TF's mass onto the 20% of pairs it does not penalize, which are exactly the held-out pairs used for evaluation (an "absorption pool");
  - the L1 penalty concentrates each TF on a single gene (the median TF keeps 1 non-zero gene at λ-fraction ≥ 0.01).
- **A lasso on W = aG works, and it changes which score is best.** At λ = 10 (chosen on validation), the aG ranking reaches test AUPRC 0.0876, compared with 0.0183 for aG and 0.0733 for z in the unpenalized fit. Its top-1,000 hits are 106, against 109 for base z. Each TF keeps about 900 target genes, and 184 of 186 TFs stay active.
- **The signed G prior adds nothing on top of the lasso** (differences ≤ 0.002 AUPRC). It raises the sign accuracy of the prior edges from 74% to 94%, but only by zeroing the wrongly signed ones.
- **The scoring method matters as much as the model.** Without the lasso, z beats aG by a factor of 4; with L1 on G, the two scores disagree about which method is better. Methods must be compared with the same score.

## Model and losses

### Common model

All fits are the scalar TF-only negative-binomial model with total-count size factors (`--model tf_only --size_factor total`, 20,000 steps, `--patience 100`). For cell i, gene g:

    x_ig ~ NB(mu_ig, theta_g)
    log mu_ig = log s_i + log p_g + beta_{strain(i), g} - 1[i is a knockdown of TF j(i)] * a_{j(i)} * G_{j(i), g}

| Symbol | Meaning | Constraint |
|---|---|---|
| s_i | total-count size factor | fixed |
| p_g | baseline expression of gene g | p_g ≥ 0 |
| β_{k,g} | strain effect | β_{1,g} = 0 |
| a_j | activity scale of TF j | a_j ≥ 0 |
| G_j | TF j's loading over genes | ‖G_j‖₂ = 1 |
| W_jg = a_j G_jg | edge weight (`state_dict['W']`); positive = activation | — |
| θ_g | NB dispersion | estimated before the fit, fixed |

The NLL is summed over the kept entries (the knocked-down TF's own gene and dCas9 / TetR are excluded); N is their number. Constraints are enforced by projection after each Adam step. All 186 TFs have knockdown cells.

### Loss for each kind of fit

Every fit minimizes

    L = [ NLL + λ_G R_G + λ_off R_off ] / N

with the penalty terms

    R_G   = Σ_{(j,g) ∈ E_prior} relu(m − s_jg G_jg)²        signed G prior, margin m = 0
    R_off = Σ_{(j,g) ∈ M} |X_jg|,   X = G  or  X = W = aG     off-penalty on the mask M

where E_prior is the 2,025 prior edges of the seed-42 split, s_jg ∈ {−1, +1} is their RegulonDB sign, and M is either the penalized negatives N_pen (see "Edge sets and evaluation") or every pair.

| Fit family | Run names | λ_G R_G | λ_off R_off | λ_off |
|---|---|---|---|---|
| base | `base` | — | — | — |
| G prior | `gprior` | ✓ | — | — |
| G prior + negative penalty on G | `gprior_neg_F` | ✓ | Σ_{N_pen} \|G_jg\| | F · NLL₀ / R_off(init), F = 1e-3, 1e-2, 1e-1, 1 |
| L1 on G | `l1_F` | — | Σ_{all} \|G_jg\| | F · NLL₀ / R_off(init), F = 1e-3, 1e-2, 1e-1, 1 |
| G prior + negative penalty on W | `gprior_negW_L` | ✓ | Σ_{N_pen} \|a_j G_jg\| | L = 3, 10, 30, 100 |
| lasso on W | `l1W_L` | — | Σ_{all} \|a_j G_jg\| | L = 3, 10, 30, 100 |
| G prior + lasso on W | `gprior_l1W_L` | ✓ | Σ_{all} \|a_j G_jg\| | L = 3, 5, 10, 30 |

- **λ_G** = 0.01 · NLL₀ / R_G(init) = 2.26 × 10⁶ in every prior fit. This is the validation choice of the previous report (`--g_prior split --margin 0 --prior_fraction 0.01`).
- **λ_off for the G penalties** is set relative to the initial loss (`--off_fraction F`), like λ_G. F = 1e-3, 1e-2, 1e-1 and 1 give λ_off = 7.5, 75, 752 and 7,518 for the negative penalty, and 6.0, 60, 598 and 5,979 for L1 on all of G.
- **λ_off for the W penalties** is absolute (`--off_lambda L`), on the scale of the summed NLL. Near the unpenalized solution, the lasso sets W_jg to zero roughly when λ > |Ŵ_jg| / SE_jg², with Ŵ and SE from the base fit and its Wald step. The quantiles of |Ŵ| / SE² in the base fit are 3.2 (50%), 11.6 (80%), 32 (95%) and 73 (99%). So L = 3, 10, 30 and 100 were chosen to zero about 50, 80, 95 and 99% of the pairs. The fits zeroed 48, 77, 96 and 99.7%.

### Why a penalty on G cannot shrink G

With ‖G_j‖₂ = 1, a penalty on G cannot make the row smaller; it can only redistribute its mass:
- **L1.** ‖G_j‖₁ ≥ ‖G_j‖₂ = 1, with equality only when G_j has a single non-zero entry. A strong L1 on G therefore drives each TF onto one gene.
- **Negative penalty.** Σ_{N_pen} |G_jg| is smallest when all of G_j's mass sits on the unpenalized pairs: the annotated edges and the 20% held-out negatives.
- **L2** (`--off_norm l2`, not run) equals 1 − (G_j's squared mass on the unpenalized pairs), so it only moves mass, without any sparsity.

**Dropping the constraint does not help.** In the scalar model, a_j and G_jg enter only through their product W_jg = a_j G_jg; the unit norm exists to fix that scale. Without it, a penalty on G alone could be made arbitrarily small by scaling a up and G down, with the same fit. The meaningful target is the product W = aG, where the penalty is an ordinary lasso: a_j is free to shrink, so it can make a whole row smaller.

## Edge sets and evaluation

**Positive edges.** The seed-42 per-TF split of the signed RegulonDB edges, unchanged from the previous report: 2,025 prior, 682 validation and 680 test edges. Validation and test edges are never in the prior or in a `negatives` penalty.

**Negative pairs.** `src/g_prior.py:split_negatives` splits each TF's unannotated pairs with the same seed (but an independent random stream):

| Set | Pairs | Penalized by `negatives` fits? | Penalized by `all` fits? |
|---|---|---|---|
| validation negatives | 72,838 | no | yes |
| test negatives | 72,838 | no | yes |
| penalized negatives N_pen | 582,799 | yes | yes |
| annotated pairs (prior, validation, test, dual, other) | the rest | no | yes |

The split is computed for every fit and stored in the checkpoint (`neg_validation_edges`, `neg_test_edges`), so all fits are scored on the same pairs.

**Scopes used in this report.** `src/evaluate_edges.py` has two new scopes:

| Name here | Scope | Positives | Candidates | Random AUPRC |
|---|---|---|---|---|
| **val** | `validation_np` | 682 validation edges | + 72,838 validation negatives = 73,458 | 0.0093 |
| **test** | `holdout_np` | 680 test edges | + 72,838 test negatives = 73,464 | 0.0093 |

In both scopes, the positives and the negatives were treated the same way by every fit: both unpenalized for `negatives` fits, both penalized for `all` fits. The λ of each family is chosen on val; test is reported for the whole grid.

**Why not the usual holdout scope.** The old `holdout` scope uses *all* unannotated pairs as negatives. For a `negatives` fit, 80% of those were penalized while the test edges were not, so the fit has been told which candidates are not edges. Its numbers inflate without any real gain: for example, z AUPRC 0.0140 → 0.0352 for `gprior_neg_1` and 0.0140 → 0.0232 for `gprior_negW_100`. They are kept in `edge_metrics.csv` but not used here.

**Scores.** Every fit is ranked three ways:
- **G** = |G_jg|;
- **aG** = |a_j G_jg| = |W_jg|;
- **z** = |a_j G_jg| / SE_jg, the exact per-gene Wald statistic from `src/uncertainty.py`. For penalized fits it is computed at the penalized estimate and used only as a ranking score.

The same caveat as before applies: the test edges were looked at during development, so the test numbers are exploratory.

## Round 1: penalty on G

**Plan.** Four arms: (1) base, no penalty; (2) the signed G prior; (3) the G prior plus the negative penalty on G; (4) L1 on all of G without the prior. λ fractions 1e-3, 1e-2, 1e-1 and 1.

| fit | val AUPRC aG | val AUPRC z | test AUPRC G | test AUPRC aG | test AUPRC z | test hits@1k aG / z | test hits@5k aG / z | NLL/entry |
|---|---|---|---|---|---|---|---|---|
| base | 0.0189 | 0.0913 | 0.0157 | 0.0183 | 0.0733 | 44 / 109 | 119 / 176 | 1.3563 |
| gprior | 0.0186 | 0.0910 | 0.0158 | 0.0183 | 0.0734 | 44 / 107 | 120 / 176 | 1.3564 |
| gprior_neg_1e-3 | 0.0150 | 0.0934 | 0.0161 | 0.0161 | 0.0777 | 11 / 107 | 107 / 174 | 1.3564 |
| gprior_neg_1e-2 | 0.0147 | 0.0936 | 0.0166 | 0.0158 | 0.0778 | 8 / 107 | 109 / 179 | 1.3568 |
| gprior_neg_1e-1 | 0.0148 | **0.0938** | 0.0162 | 0.0158 | **0.0783** | 6 / 105 | 109 / 179 | 1.3598 |
| gprior_neg_1 | 0.0173 | 0.0917 | 0.0149 | 0.0169 | 0.0761 | 39 / 106 | 117 / 180 | 1.3683 |
| l1_1e-3 | 0.0221 | 0.0889 | 0.0193 | 0.0195 | 0.0737 | 43 / 101 | 128 / 175 | 1.3573 |
| l1_1e-2 | **0.0558** | 0.0695 | 0.0479 | **0.0502** | 0.0552 | 78 / 83 | 154 / 153 | 1.3671 |
| l1_1e-1 | 0.0334 | 0.0310 | 0.0190 | 0.0278 | 0.0241 | 30 / 30 | 56 / 56 | 1.3714 |
| l1_1 | 0.0167 | 0.0145 | 0.0116 | 0.0154 | 0.0134 | 19 / 20 | 55 / 53 | 1.3753 |

**Diagnostics** (from `diagnostics.csv`). Shares are medians over TFs of each TF's squared mass. "Zero" means |W| < 10⁻³, since Adam without a proximal step does not reach exact zeros.

| fit | TFs with a > 1 | non-zero genes / TF | top-5 genes' share | share on unpenalized held-out pairs | mean \|W\| held-out neg. / penalized neg. |
|---|---|---|---|---|---|
| base | 186 | 3,907 | 0.02 | 0.20 | 0.32 / 0.32 |
| gprior_neg_1e-3 | 186 | 3,724 | 0.08 | 0.52 | 0.42 / 0.25 |
| gprior_neg_1e-2 | 186 | 3,505 | 0.16 | 0.98 | 1.07 / 0.16 |
| gprior_neg_1e-1 | 186 | 2,734 | 0.17 | 0.999 | 1.54 / 0.038 |
| l1_1e-3 | 171 | 3,702 | 0.13 | 0.19 | 0.24 / 0.24 |
| l1_1e-2 | 80 | **1** | 0.83 | — | 0.033 / 0.034 |
| l1_1e-1 | 31 | 1 | 1.00 | — | 0.003 / 0.003 |

The held-out pairs (validation and test edges plus held-out negatives) are 20% of all pairs, so 0.20 is the share expected with no redistribution.

**What round 1 shows:**
- **The G prior alone does nothing on held-out edges**, as in the previous report.
- **The negative penalty creates an absorption pool.** The penalized negatives are pushed down (mean |W| 0.32 → 0.04), but each TF's mass moves almost entirely (98–99.9%) onto the unpenalized held-out pairs. The model has not stopped learning; it has moved its weight to where the penalty does not reach. The held-out negatives are inflated (mean |W| 0.32 → 1.54), so they take the top of the aG ranking: aG top-1,000 hits fall from 44 to 6–11, while top-5,000 hits barely change. z improves slightly (0.0733 → 0.0783 on test, 0.0913 → 0.0938 on val), but with no more top-1,000 hits.
- **L1 on G collapses the rows.** From F = 1e-2 the median TF keeps one non-zero gene, and only 80 of 186 TFs keep a > 1. G and aG AUPRC rise (0.018 → 0.050) because each surviving TF's single gene is often a real target, but this is not a usable network. z falls (0.073 → 0.055), because the switched-off TFs have z ≈ 0 for all their true targets.
- **The scores disagree about which method is better.** With no or weak penalty, z beats aG by a factor of 4 (hits@1k 109 vs 44). All three scores have nearly the same AUROC (≈ 0.63), so the difference is entirely at the top of the ranking: z divides by SE, which suppresses large chance effects on low-count, noisy genes. With L1 on G, aG says the method improves (0.018 → 0.050) while z says it gets worse (0.073 → 0.055).
- **No proximal step is needed.** The penalty's relative fluctuation over the last 10 logged points is 1.6–3.3% for F ≤ 1e-2, and the penalized entries of G reach about 10⁻⁵. The failure comes from the constraint, not the optimizer.

## Round 2: penalty on W = aG

**Change.** `--off_target W` penalizes Σ |a_j G_jg| instead of Σ |G_jg|, and `--off_lambda` sets an absolute λ, calibrated from |Ŵ| / SE² of the base fit (see "Loss for each kind of fit").

| fit | val AUPRC aG | val AUPRC z | test AUPRC G | test AUPRC aG | test AUPRC z | test hits@1k aG / z | test hits@5k aG / z | NLL/entry |
|---|---|---|---|---|---|---|---|---|
| base | 0.0189 | 0.0913 | 0.0157 | 0.0183 | 0.0733 | 44 / 109 | 119 / 176 | 1.3563 |
| l1_1e-2 (L1 on G) | 0.0558 | 0.0695 | 0.0479 | 0.0502 | 0.0552 | 78 / 83 | 154 / 153 | 1.3671 |
| gprior_negW_3 | 0.0187 | **0.0925** | 0.0153 | 0.0192 | **0.0762** | 44 / 106 | 120 / 184 | 1.3592 |
| gprior_negW_10 | 0.0201 | 0.0918 | 0.0157 | 0.0209 | 0.0749 | 47 / 106 | 128 / 179 | 1.3622 |
| gprior_negW_30 | 0.0223 | 0.0851 | 0.0165 | 0.0218 | 0.0703 | 54 / 97 | 156 / 171 | 1.3651 |
| gprior_negW_100 | 0.0264 | 0.0775 | 0.0174 | 0.0250 | 0.0656 | 56 / 92 | 161 / 158 | 1.3685 |
| l1W_3 | 0.0943 | 0.0914 | 0.0729 | 0.0877 | 0.0758 | 105 / 107 | 174 / 163 | 1.3598 |
| **l1W_10** | **0.1005** | 0.0859 | 0.0815 | **0.0876** | 0.0705 | 106 / 99 | 153 / 141 | 1.3634 |
| l1W_30 | 0.0815 | 0.0706 | 0.0612 | 0.0705 | 0.0587 | 86 / 84 | 127 / 129 | 1.3678 |
| l1W_100 | 0.0407 | 0.0398 | 0.0266 | 0.0330 | 0.0310 | 40 / 40 | 136 / 138 | 1.3725 |

| fit | TFs with a > 1 | \|W\| < 10⁻³ | non-zero genes / TF | top-5 genes' share | mean \|W\| held-out neg. / penalized neg. | late oscillation |
|---|---|---|---|---|---|---|
| base | 186 | 0.7% | 3,907 | 0.02 | 0.32 / 0.32 | — |
| l1_1e-2 (L1 on G) | 80 | 77% | 1 | 0.83 | 0.033 / 0.034 | 3.3% |
| gprior_negW_3 | 186 | 38% | 2,440 | 0.08 | 0.30 / 0.053 | 1.3% |
| gprior_negW_10 | 186 | 61% | 1,512 | 0.07 | 0.28 / 0.015 | 4.6% |
| gprior_negW_30 | 181 | 76% | 946 | 0.04 | 0.22 / 0.0038 | 13% |
| gprior_negW_100 | 104 | 88% | 786 | 0.02 | 0.11 / 0.0008 | 21% |
| l1W_3 | 186 | 48% | 2,058 | 0.14 | 0.054 / 0.053 | 0.6% |
| l1W_10 | 184 | 77% | 900 | 0.23 | 0.015 / 0.015 | 1.0% |
| l1W_30 | 62 | 96% | 187 | 0.18 | 0.0034 / 0.0033 | 1.7% |
| l1W_100 | 16 | 99.7% | 0 | 0.00 | 0.0007 / 0.0006 | 3.2% |

**What round 2 shows:**
- **The collapse is gone.** At λ = 10 each TF keeps about 900 targets and 184 of 186 TFs stay active. The zero fractions (48, 77, 96%) match the 50 / 80 / 95% predicted from |Ŵ| / SE², which confirms the λ calibration.
- **The lasso on W (l1W) is the best method so far.** λ = 10, chosen on val (0.1005), gives test aG AUPRC 0.0876: about 20% above base z (0.0733) and 75% above L1 on G (0.0502). For the first time aG and z are on par at the top of the ranking (106 hits@1k vs 109 for base z), because the lasso does what dividing by SE does: it suppresses estimates that are large only because they are noisy. The costs:
  - NLL per entry rises by about 0.007;
  - AUROC (aG) falls from 0.63 to 0.59, because many candidates are tied at zero;
  - top-5,000 hits are below base z (153 vs 176), for the same reason.
- **The negative penalty on W shows no absorption pool, and no gain.** The held-out negatives stay near their base level (|W| 0.28–0.30 at λ ≤ 10, vs 0.32), while the penalized ones go to 0.015. But that is exactly why it cannot help: the model is nearly separable by gene, so penalizing other pairs barely changes the unpenalized held-out estimates. The small aG gain at large λ (0.018 → 0.025) comes from shrinking a_j of weak TFs, an indirect TF-level effect. The penalty acts exactly where a fair evaluation cannot look; scoring the pairs it acts on would mean telling the model that unknown pairs are not edges, which is leakage.
- **Still no proximal step needed.** Late oscillation is 0.6–1.7% for l1W at the useful λ. Only gprior_negW at λ ≥ 30 oscillates noticeably (13–21%), outside the useful range.

## Round 3: lasso on W + G prior

| fit | val AUPRC aG | val AUPRC z | test AUPRC G | test AUPRC aG | test AUPRC z | test hits@1k aG / z | test hits@5k aG / z | NLL/entry |
|---|---|---|---|---|---|---|---|---|
| base | 0.0189 | 0.0913 | 0.0157 | 0.0183 | 0.0733 | 44 / 109 | 119 / 176 | 1.3563 |
| gprior | 0.0186 | 0.0910 | 0.0158 | 0.0183 | 0.0734 | 44 / 107 | 120 / 176 | 1.3564 |
| l1W_3 | 0.0943 | 0.0914 | 0.0729 | 0.0877 | 0.0758 | 105 / 107 | 174 / 163 | 1.3598 |
| **l1W_10** | **0.1005** | 0.0859 | 0.0815 | 0.0876 | 0.0705 | 106 / 99 | 153 / 141 | 1.3634 |
| gprior_l1W_3 | 0.0942 | 0.0914 | 0.0737 | 0.0876 | 0.0763 | 105 / 106 | 173 / 163 | 1.3599 |
| gprior_l1W_5 | 0.0989 | 0.0901 | 0.0789 | **0.0898** | 0.0747 | 108 / 106 | 167 / 155 | 1.3614 |
| **gprior_l1W_10** | **0.1001** | 0.0866 | 0.0823 | 0.0877 | 0.0709 | 106 / 99 | 154 / 141 | 1.3636 |
| gprior_l1W_30 | 0.0829 | 0.0721 | 0.0619 | 0.0720 | 0.0605 | 87 / 85 | 124 / 121 | 1.3677 |

**Effect of the prior on the 2,025 prior edges:**

| fit | prior edges with W = 0 | sign accuracy on non-zero prior edges | mean \|W\| prior edges / other pairs |
|---|---|---|---|
| base | 0.2% | 61% | 0.59 / 0.32 |
| gprior | 21% | 78% | 0.39 / 0.32 |
| l1W_10 | 64% | 74% | 0.22 / 0.016 |
| gprior_l1W_10 | 72% | **94%** | 0.19 / 0.016 |

**What round 3 shows:**
- **At the same λ, the prior changes held-out results by at most 0.002 AUPRC.** The validation choice is λ = 10 with or without the prior (test aG 0.0876 vs 0.0877). gprior_l1W_5 reaches 0.0898 on test, which is within noise.
- **The prior acts only on the prior edges, and only by deleting.** It raises their sign accuracy from 74% to 94%, but by pushing wrongly signed edges to zero (W = 0 on 64% → 72% of them), not by flipping them. With margin 0, relu(−s·G)² penalizes only a wrong sign and never rewards a larger correct one, so it cannot change the estimates of edges it does not see.

## All fits

Val = `validation_np`, test = `holdout_np`. Bold rows are each family's validation choice: the λ and score (aG or z) with the highest val AUPRC in the family. That is z for `gprior_neg`, `l1` and `gprior_negW`, and aG for `l1W` and `gprior_l1W`.

| fit | val AUPRC aG | val AUPRC z | test AUPRC G | test AUPRC aG | test AUPRC z | test hits@1k aG / z | test hits@5k aG / z | NLL/entry |
|---|---|---|---|---|---|---|---|---|
| **base** | 0.0189 | 0.0913 | 0.0157 | 0.0183 | 0.0733 | 44 / 109 | 119 / 176 | 1.3563 |
| **gprior** | 0.0186 | 0.0910 | 0.0158 | 0.0183 | 0.0734 | 44 / 107 | 120 / 176 | 1.3564 |
| gprior_neg_1e-3 | 0.0150 | 0.0934 | 0.0161 | 0.0161 | 0.0777 | 11 / 107 | 107 / 174 | 1.3564 |
| gprior_neg_1e-2 | 0.0147 | 0.0936 | 0.0166 | 0.0158 | 0.0778 | 8 / 107 | 109 / 179 | 1.3568 |
| **gprior_neg_1e-1** | 0.0148 | 0.0938 | 0.0162 | 0.0158 | 0.0783 | 6 / 105 | 109 / 179 | 1.3598 |
| gprior_neg_1 | 0.0173 | 0.0917 | 0.0149 | 0.0169 | 0.0761 | 39 / 106 | 117 / 180 | 1.3683 |
| **l1_1e-3** | 0.0221 | 0.0889 | 0.0193 | 0.0195 | 0.0737 | 43 / 101 | 128 / 175 | 1.3573 |
| l1_1e-2 | 0.0558 | 0.0695 | 0.0479 | 0.0502 | 0.0552 | 78 / 83 | 154 / 153 | 1.3671 |
| l1_1e-1 | 0.0334 | 0.0310 | 0.0190 | 0.0278 | 0.0241 | 30 / 30 | 56 / 56 | 1.3714 |
| l1_1 | 0.0167 | 0.0145 | 0.0116 | 0.0154 | 0.0134 | 19 / 20 | 55 / 53 | 1.3753 |
| **gprior_negW_3** | 0.0187 | 0.0925 | 0.0153 | 0.0192 | 0.0762 | 44 / 106 | 120 / 184 | 1.3592 |
| gprior_negW_10 | 0.0201 | 0.0918 | 0.0157 | 0.0209 | 0.0749 | 47 / 106 | 128 / 179 | 1.3622 |
| gprior_negW_30 | 0.0223 | 0.0851 | 0.0165 | 0.0218 | 0.0703 | 54 / 97 | 156 / 171 | 1.3651 |
| gprior_negW_100 | 0.0264 | 0.0775 | 0.0174 | 0.0250 | 0.0656 | 56 / 92 | 161 / 158 | 1.3685 |
| l1W_3 | 0.0943 | 0.0914 | 0.0729 | 0.0877 | 0.0758 | 105 / 107 | 174 / 163 | 1.3598 |
| **l1W_10** | 0.1005 | 0.0859 | 0.0815 | 0.0876 | 0.0705 | 106 / 99 | 153 / 141 | 1.3634 |
| l1W_30 | 0.0815 | 0.0706 | 0.0612 | 0.0705 | 0.0587 | 86 / 84 | 127 / 129 | 1.3678 |
| l1W_100 | 0.0407 | 0.0398 | 0.0266 | 0.0330 | 0.0310 | 40 / 40 | 136 / 138 | 1.3725 |
| gprior_l1W_3 | 0.0942 | 0.0914 | 0.0737 | 0.0876 | 0.0763 | 105 / 106 | 173 / 163 | 1.3599 |
| gprior_l1W_5 | 0.0989 | 0.0901 | 0.0789 | 0.0898 | 0.0747 | 108 / 106 | 167 / 155 | 1.3614 |
| **gprior_l1W_10** | 0.1001 | 0.0866 | 0.0823 | 0.0877 | 0.0709 | 106 / 99 | 154 / 141 | 1.3636 |
| gprior_l1W_30 | 0.0829 | 0.0721 | 0.0619 | 0.0720 | 0.0605 | 87 / 85 | 124 / 121 | 1.3677 |

Source: `experiments/negative_penalty/runs/negpen_20261201/summary.md` (and `summary.csv`); diagnostics in `diagnostics.csv` in the same folder.

## Conclusions

1. **Drop the negative-edge penalty.** On G it creates an absorption pool; on W it leaves the evaluated pairs unchanged. In both cases it acts only on pairs that a fair evaluation cannot score, so its benefit cannot be shown with RegulonDB held out this way. It would only make sense with a reference network close to complete, where "unannotated" means "absent".
2. **Never penalize G directly.** The unit-norm constraint turns any penalty on G into a redistribution of mass. Penalties belong on W = aG.
3. **Keep the lasso on W** (`--off_target W --off_scope all --off_lambda 10`, λ = 5–10). It gives the best aG ranking so far: on par with the unpenalized z ranking at the top (106 vs 109 hits@1k), with higher AUPRC (0.0876 vs 0.0733), and a sparse network of about 900 targets per TF, without needing the Wald step.
4. **The signed G prior stays neutral**, alone or with the lasso. It only cleans up the signs of the edges it was given.
5. **Always compare methods with the same score**, and report G, aG and z side by side: the ranking of methods changes with the score.

**Possible next steps:**
- a finer λ grid between 3 and 10 (5 and 7), with a per-TF bootstrap of the test differences;
- the lasso on W on top of the global-program offset (`--offset_from results/global_program_total_rank3.pt`), which gave the best z ranking in the previous report;
- a weighted lasso, with a larger λ on unannotated pairs than on annotated ones; as with conclusion 1, its effect would be hard to measure fairly;
- a margin > 0 in the G prior, which actively pushes known edges to a minimum size; given the mechanism above, little gain is expected on unseen edges.

## How to run

All commands run from the repository root, in the environment of the README, on a GPU. One fit takes 1.5–5 minutes on an L40S, plus the Wald step.

    # lasso on W = a G (the setting worth keeping)
    python src/train.py --model tf_only --size_factor total --off_target W --off_scope all --off_lambda 10 \
        --out results/grn_tf_only_total_l1W10.pt --steps2 20000
    python src/uncertainty.py results/grn_tf_only_total_l1W10.pt

    # G prior + negative penalty on G (held-out negatives exempt)
    python src/train.py --model tf_only --size_factor total --g_prior split --margin 0 --prior_fraction 0.01 \
        --off_fraction 0.1 --off_scope negatives --out results/grn_gprior_neg.pt --steps2 20000

    # score in every scope, including validation_np / holdout_np
    python src/evaluate_edges.py results/grn_tf_only_total.pt results/grn_tf_only_total_l1W10.pt \
        --out results/edge_metrics_negpen.csv

    # the whole experiment: 22 fits, Wald, scoring, results table and diagnostics
    bash experiments/negative_penalty/run.sh

**New `train.py` options** (all off by default; without them, fits are unchanged):

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--off_target` | `G` / `W` | `G` | Penalize G, or W = aG (`--activity scalar` only). |
| `--off_scope` | `negatives` / `all` | `negatives` | `negatives`: N_pen only. `all`: every pair. |
| `--off_fraction` | number | 0 | λ_off = fraction · NLL₀ / R_off(init); 0 = off. |
| `--off_lambda` | number | — | Absolute λ_off; overrides `--off_fraction`. |
| `--off_norm` | `l1` / `l2` | `l1` | Penalty norm. |
| `--neg_fraction` | [0, 0.5) | 0.1 | Share of each TF's unannotated pairs held out as validation, and again as test, negatives. |

**Checkpoint contents added:** `lam_off`; `neg_validation_edges` and `neg_test_edges` (genes × TFs, every fit); `params['off_mask']` when a penalty is used; all options in `config`.

**Scripts in `experiments/negative_penalty/`:** `run.sh` (fits, scoring, summary, diagnostics), `summarize.py` (the tables above → `summary.csv`, `summary.md`), `diagnose.py` (sparsity, absorption, oscillation, prior-edge checks → `diagnostics.csv`).

### Code changes on this branch

| File | Change |
|---|---|
| `src/model.py` | `GRN(off_mask=, off_norm=, off_target=)` and `penalty_off_G()`. |
| `src/g_prior.py` | `network_pairs()` and `split_negatives()`; `prior_edges()` also returns `neg_validation`, `neg_test` and `off`. |
| `src/train.py` | The `--off_*` and `--neg_fraction` options; λ_off in the loss and the checkpoint. |
| `src/uncertainty.py` | Rebuilds the model with its off-mask, so the Wald step runs on penalized checkpoints. |
| `src/evaluate_edges.py` | `validation_np` / `holdout_np` scopes, `--cells_only`, penalty columns in the output. |
| `tests/check_model.py` | The negative split covers every pair exactly once and does not depend on the prior mode; L1 and L2 penalties decrease during a fit and keep ‖G_j‖ = 1; the W penalty equals Σ\|a_j G_jg\| and shrinks a; `--off_target W` is refused for cell-level activity. |
