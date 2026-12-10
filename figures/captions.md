# Captions for the presentation figures

All figures use the models fitted with total-count size factors in `results/`. They are drawn by
`reproducibility/make_figures.py` (figures 1–10, needs `data/adata_filt.h5ad`), `reproducibility/make_schematic.py`
(figure 5) and `reproducibility/sigma_diagnostics.py` (figures 12–14); the first and last print the numbers quoted
here. Three of them also appear in the report: `fig3_target_expression.png` is report Figure 1,
`fig6c_cumulative_hits_sigma.png` is report Figure 2, and `fig13d_absorbed_racr_iscr.png` is report Figure 5.

Terms used throughout:
- **TF–gene pair**: a TF and any gene other than the TF's own gene; 731,910 pairs for 186 TFs and 3,936 genes.
- **Annotated interaction** (known edge): one of the 3,621 RegulonDB interactions with "confirmed" or "strong"
  evidence between a screened TF and a measured gene.
- **Effect**: the TF-only model's $a_jG_{jg}$, the log fold change of gene $g$ after knockdown of TF $j$ with its
  sign reversed.
- **Wald z**: the effect divided by its standard error. **Responding gene**: $|z|>3$ in the TF-only model.
- **Adjusted p**: the Wald p-value adjusted by Benjamini–Hochberg across the genes of each TF.
- **Sigma factor model**: the TF-only model refitted on top of one mixture of seven sigma factor programs per
  knockdown (report Section 3.2).

## Figures 1–10: the TF-only model and its ranking

**Figure 1** (`fig1_effects_vs_deseq2.png`). The TF-only model and DESeq2 estimate the same fold changes. Each point
is one of the 9,230 TF–gene pairs that DESeq2 reports as significant (adjusted p < 0.05). The x-axis is DESeq2's
log2 fold change; the y-axis is the TF-only model's, $-a_jG_{jg}/\ln 2$. Pearson r = 0.980, and the two agree in
sign for 99.4% of pairs. The empty band around zero arises because DESeq2 reports only pairs with clear changes.

**Figure 2** (`fig2_edge_recovery.png`). Ranking by Wald z recovers annotated interactions; ranking by effect size
does not. Precision against recall when all 731,910 pairs are ranked by each score (recall shown up to 0.3). AUPRC:
0.057 for the TF-only model ranked by |Wald z|, 0.047 for DESeq2, 0.0095 for the TF-only model ranked by |effect|,
and 0.0049 for a random ranking. The DESeq2 curve ends at recall 0.17 because DESeq2 reports only its 9,230
significant pairs.

**Figure 3** (`fig3_target_expression.png`; report Figure 1). Ranking by effect size selects lowly expressed genes.
Distributions of mean expression in the 782 control clones (log10 normalized counts) for the target genes of the
5,000 top-ranked pairs under each ranking, and for all genes (gray). Medians: 0.014 for |effect|, 4.5 for |Wald z|,
1.8 for DESeq2 and 0.57 for all genes. Genes with a mean below 0.001 are placed in the leftmost bin.

**Figure 3b** (`fig3b_target_expression_logfc.png`). As Figure 3, without the Wald z ranking: the comparison of
effect size with DESeq2 shown before the Wald z-statistic is introduced.

**Figure 3c** (`fig3c_target_expression_sigma.png`). As Figure 3, with the sigma factor model ranked by |Wald z|
added. Its top-ranked target genes are expressed like those of the TF-only model (median 4.6 against 4.5).

**Figure 5** (`fig5_activity_schematic.png`). Three ways to constrain the TF activity matrix $A$, shown for four
TFs. Left, the model used: TF $j$ has one activity $a_j$ in every clone except its own knockdowns, where it is zero,
so $G_j$ is the total knockdown response of TF $j$ (186 activity parameters). Middle, a possible extension: a
knockdown may also change the activities of a few other TFs (orange), which would separate direct effects from
effects passed on through those TFs; without a sparsity penalty or other constraint this split is not determined.
Right, a free activity for every clone and TF (about 1.9 million values for 10,209 clones and 186 TFs): then
$(AM, M^{-1}G)$ fits as well as $(A, G)$ for any invertible matrix $M$, so rows of $G$ no longer correspond to TFs.

**Figure 6** (`fig6_cumulative_hits.png`). The Wald ranking and DESeq2 recover the same number of annotated
interactions at the top of the ranking. Number of annotated interactions among the $K$ top-ranked pairs, for
$K$ up to 500. At $K=500$: 164 for |Wald z|, 168 for DESeq2, 13 for |effect|, and 2.5 expected for a random
ranking (dashed line).

**Figure 6b** (`fig6b_cumulative_hits_logfc.png`). As Figure 6, without the Wald z ranking.

**Figure 6c** (`fig6c_cumulative_hits_sigma.png`; report Figure 2). As Figure 6, with the sigma factor model ranked
by |Wald z| added (164 annotated interactions among the top 500, the same as the TF-only model).

**Figure 8** (`fig8_edge_fate.png`). Most annotated interactions cannot be recovered from these knockdown responses.
Each of the 3,621 annotated interactions is assigned to the first group that applies: the TF's knockdown changes
fewer than five genes (adjusted p < 0.05; 85 TFs, 1,373 interactions, 38%); the target gene averages fewer than
0.1 normalized reads per control clone (660, 18%); the interaction itself has adjusted p < 0.05 (recovered; 610,
17%); otherwise missed (978, 27%).

**Figure 9** (`fig9_per_tf_ap.png`). The Wald ranking also recovers each TF's own targets better than DESeq2. Each
point is one of the 110 TFs with at least five annotated targets. For each TF, its genes are ranked by |Wald z|
(x-axis) or by DESeq2's |log2 fold change| on its significant genes (y-axis, other genes tied at zero), and the
average precision (AP) measures how well the TF's annotated targets rank among its own genes. The Wald ranking
gives the higher AP for 91 TFs and DESeq2 for 17. Gray: TFs whose knockdown changes fewer than five genes. Values
below 0.002 are shown at 0.002.

**Figure 10** (`fig10_top_pairs_by_tf.png`). A few TFs with broad responses fill the top of the ranking. Number of
pairs among the 1,000 top-ranked by |Wald z| for the eight TFs with the most pairs; the blue part counts annotated
interactions. Five TFs (RacR, IscR, MetJ, PdhR and Fis) contribute 447 of the 1,000 pairs, of which 23 are
annotated; by contrast, 13 of Lrp's 33 pairs are annotated.

## Figures 12–14: the sigma factor model

In the sigma factor model, each knockdown $r$ has a mixture $W_r$ of seven programs $P_k$ (all control clones share
one mixture $W_0$), and the penalty $R(P)$ rewards each program for loading on the annotated targets of its sigma
factor. For a gene, its *share* of program $k$ is $P_{kg}/\sum_{k'}P_{k'g}$; a gene *belongs to* a program when
that program carries more than half of its baseline expression under the control mixture.

**Figure 12a** (`fig12a_program_assignment.png`). The fitted programs follow the RegulonDB annotation where one
exists. Rows: genes annotated to each sigma factor, and the 2,035 genes without a sigma factor annotation. Columns:
the fitted programs. Each cell is the mean share of the row's genes in the column's program. Annotated genes place
68–98% of their loading on their own sigma factor's program; unannotated genes, which the penalty does not
constrain, spread their loading over all seven programs (6–21% each).

**Figure 12b** (`fig12b_program_size.png`). Programs with few annotated genes absorb many unannotated genes. For each
sigma factor, the number of genes annotated to it (gray) and the number of genes that belong to its program,
divided into annotated (blue) and unannotated (orange) genes. The σ54 program contains 291 genes, 193 of them
unannotated; the σ19 (FecI) program contains 36 genes, 31 of them unannotated, although FecI has only 5 annotated
targets.

**Figure 13a** (`fig13a_z_scatter.png`). How adding the sigma factor programs changes the Wald z-statistics of two
TFs. Each point is a gene; the axes are its z-statistic in the TF-only model (x) and in the sigma factor model (y);
blue points are annotated targets. Titles give the median ratio of |z| between the two models among responding
genes. For RacR, the TF with the largest mixture change, |z| falls to ×0.79 for annotated targets and ×0.47 for
other genes; for CRP the change is small (×0.98 and ×0.94).

**Figure 13b** (`fig13b_change_known_vs_other.png`). Across all TFs, adding the sigma factor programs changes |z| by
a few percent in both directions. Distribution of the ratio of |z| in the sigma factor model to |z| in the TF-only
model, for the 737 annotated interactions and the 11,876 other pairs with $|z|>3$ in the TF-only model. Median 0.98
(interquartile range 0.96–1.01) for annotated interactions and 0.96 (0.78–1.02) for other pairs. The Spearman
correlation of |z| between the two models over all pairs is 0.93.

**Figure 13c** (`fig13c_top_pairs_before_after.png`). The same TFs fill the top of the ranking in both models.
Pairs among the 1,000 top-ranked, for the eight TFs with the most, in the TF-only model (upper bars) and the sigma
factor model (lower bars); darker parts count annotated interactions. The five TFs with broad responses contribute
447 pairs before and 443 after; 809 of the 1,000 pairs are the same in both models, and the number of annotated
interactions among them changes from 251 to 257.

**Figure 13d** (`fig13d_absorbed_by_program.png`). The sigma factor component shifts entire programs rather than
individual gene responses. Each point is a responding gene of the knockdown of RacR, IscR or CRP. The x-axis is its
log2 fold change in the TF-only model; the y-axis is the part of that change absorbed by the sigma factor
component, $\log_2(W_rP_g/W_0P_g)$. Points on the solid line ($y=0$) are not absorbed; points on the dashed line
($y=x$) are absorbed completely. Color indicates the program a gene belongs to; outlined points are annotated
targets. Genes of the same program form horizontal bands because the component moves each program as a whole.
Median fraction absorbed: RacR 41% of its annotated targets' fold change and 62% of other genes'; IscR 0% and 16%;
CRP 2% and 7%.

**Figure 13d, two panels** (`fig13d_absorbed_racr_iscr.png`; report Figure 5). The RacR and IscR panels of
Figure 13d.

**Figure 14c** (`fig14c_mixture_shifts.png`). Most knockdowns barely change the sigma factor mixture. Left: the
change of each knockdown's mixture from the control mixture, measured as half the sum of absolute differences of
the seven weights (the fraction of the mixture weight that moves); the median is 1.0% and the 90th percentile 3.9%.
Right: the change of each weight for the 12 knockdowns with the largest changes. The largest belong to TFs with
broad responses (RacR 26%, MetJ 23%) and move weight mainly from the σ19 to the σ54 program, the two programs
whose genes are mostly unannotated (Figure 12b).
