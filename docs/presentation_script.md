## slide 1 Transcription factors (TFs) regulate gene expression through activation and repression

Let me start with some biological background. One of the fundamental mechanisms controlling gene expression is transcriptional regulation. During transcription, RNA polymerase binds to the promoter of a gene and transcribes it to messenger RNA, which can then be translated into proteins. Transcription factors, or TFs, are proteins that bind to specific DNA sequences and regulate this process. An activator increases the transcription of its target gene, while a repressor reduces or inhibits transcription. We can abstract these molecular mechanisms into simple positive and negative regulatory interactions...

## slide 2 Bridging mechanistic knowledge and genome-wide transcriptional responses remains challenging

For small regulatory circuits, mechanistic models such as ODEs have succeeded in explaining and predicting system behavior. However, extending such models to the genome scale remains challenging. On the one hand, we have curated regulatory networks that summarize known molecular interactions. These networks are mechanistically interpretable, but remain incomplete and have limited quantitative predictive power on their own. On the other hand, data driven approaches, such as ICA, can capture major transcriptional programs from high-dimensional data. However, it is difficult to resolve individual regulatory interactions from these statistical patterns,  and they haven’t incorporated our existing biological knowledge.
So the motivation question of our project is....

## slide 3 A genome-wide CRISPRi transcriptomic dataset in E. coli

To address this question, we use a recently generated dataset by James, a postdoc in the Klein lab, that measures genome-wide transcriptional responses to individual gene knockdowns in E. coli. Briefly, individual bacterial cells from a pooled CRISPRi library are encapsulated. Following dCas9 induction, each cell grows into a clonal population, and the RNA from each lineage is then sequenced. What we get from this experiment is essentially two pieces of information: the gene expression profile and the identity of the KD gene of each lineage. For this project, we focus on a subset of the dataset with 10,209 lineages, expression measurements of 3,936 genes, across 185 different TF KDs and nontargeting controls. Our goal is to model these gene expression profiles and infer the underlying regulatory interactions between transcription factors and their target genes.

## slide 4 A model inferring TRN from perturbation responses

Here is our initial model for inferring TRN from perturbation data. Our basic assumption is that, at steady state, gene expression is a function of TF activities. We model this as the product of a TF activity matrix A and a regulatory network matrix G, plus a basal expression term C. Here, G is the key parameter of interest, where each entry represents the regulatory effect of a TF on a gene.

To make the inferred G correspond to individual TFs rather than arbitrary latent factors, we impose two constraints. First, each TF has a constant activity a_j under our experimental condition, except in lineages where that TF is knocked down, where its activity is set to zero. Under this assumption, the transcriptional response to each TF knockdown allows us to estimate its regulatory effects. Second, to remove the scaling ambiguity between A and G, we constrain each row of G to have unit L2 norm. This way, a_j captures the overall magnitude of a TF's regulatory effects, while G_j captures its regulatory pattern across genes.

To model the mRNA sequencing counts, we use a negative binomial distribution, a common choice that accounts for overdispersion in the data. α_g is the gene-wise dispersion parameter estimated from  control lineages, and the expected count μ is obtained by exponentiating the linear predictor and adjusting for sequencing depth. Wen then jointly optimize the parameters TF activity A, TRN G, gene expression baseline C by minimizing the negative log-likelihood using gradient descent, while enforcing the two constraints at each step.

To evaluate our inferred network, we calculate precision, and recall edges against known regulatory interactions curated in RegulonDB database. We will also compare our model with DESeq2 to assess whether our approach improves the recovery of direct regulatory interactions over conventional differential expression analysis.

## slide 5 Fitted parameters hardly recovers regulatory edges

To evaluate, we score every TF–gene pair by Wjg=ajGjg, rank all ~700k pairs, and ask how many of the 3,621 RegulonDB edges with confirmed or strong evidence appear near the top, using average precision as the metric. A random ranking scores 0.005. Ranking simply by the size of the estimated effect gives 0.0095, only about twice random. The figure shows why. Grey is the expression of all genes in control colonies; orange is the expression of the target genes in the 5,000 top-ranked pairs. Those targets are barely expressed: a gene with almost no reads can show a huge fold change from a handful of counts. So the problem is not the effect estimates themselves but how we rank them, which is the next ## slide.

## slide 6 Accounting for uncertainty improves the identification of true regulatory targets

Our TF-only model is essentially the same per-gene negative binomial model that DESeq2 fits, and our effect estimates agree with DESeq2’s fold changes, with a correlation of 0.98. So why does DESeq2 do better? Because it filters by statistical significance. We apply the same uncertainty calibration to our model by calculating the Wald z metric: each effect divided by its standard error. The standard error comes from the curvature of the log-likelihood at the fitted value (how sharply the likelihood of the data drops when we move an effect away from its best estimate), with the dispersion held fixed. For our design, where each colony knocks down one TF, it has this closed form: one over the summed weights of TF j’s knockdown colonies plus one over the summed weights of the controls. Each colony’s weight is roughly its expected count when counts are small, and saturates at one over the dispersion when they are large. So the standard error is large for genes with few reads, small for genes with many, and scales inversely with dispersion. This one change raises AUPRC from 0.0095 to 0.057, above DESeq2’s 0.047. 

To understand why accounting for uncertainty improves our performance, let's look at GalR as an example. GalR represses the transcription of genes involved in galactose utilization. Here, we show the distributions of the inferred regulatory weights and their corresponding Wald z scores, with known direct targets highlighted in red. While some known targets are difficult to distinguish from the background based on the raw weights alone, all five known targets become clearly separated from the background when we account for uncertainty, with the correct regulatory signs and statistically significant z scores.

## slide 7 Top predictions are dominated by a few TFs with broad transcriptional responses

However, accounting for uncertainty does not resolve another fundamental problem. A strong and statistically significant transcriptional response does not necessarily indicate direct TF regulation. Among the top 1,000 predicted interactions, almost 44 percent come from just five transcription factors. These include IscR, a regulator of iron metabolism and oxidative stress responses, and Fis, a global regulator of chromosome organization and gene expression.

To understand where these additional predictions come from, we annotated them based on existing biological knowledge. As shown on the right, only about 27% of the top predictions match known direct regulatory interactions. Many of the remaining predictions can be attributed to potential indirect regulation or broader transcriptional programs, including those associated with sigma factors and stress responses.

This suggests that a major remaining challenge is distinguishing direct regulation from broader downstream responses. So our next question is whether accounting for these broader responses can further improve regulatory network inference.

## slide 8 Modeling sigma factors to account for global responses

We propose to disentangle TF-specific regulatory effects from broader cellular responses by explicitly modeling sigma factors. Sigma factors are proteins in bacteria that guide the RNA polymerase holoenzyme to specific promoter motifs upstream of genes and help the open complex formation to start transcription. There’re only 7 types of sigma factors known in E.coli and some coordinate global transcriptional programs like house-keeping genes.
So previously, we set each gene’s baseline expression to a learned constant across all colonies, so all the perturbation effects have to be modeled through TF regulations. Now, we replace that constant with a linear combination of the 7 sigma factor programs via nonnegative matrix factorization. We model this as the product of matrix W and P, where each row in W represents the relative activity of all 7 known sigma factors in each perturbation, normalized to sum up to 1, and each column in P represents how much each gene’s transcription depends on the 7 sigma factors respectively. 
When fitting the model, we first drop the AG term and fit only W and P to the data, in order to capture the broad expression shifts with sigma programs. We then incorporate A and G to explain the remaining deviations that are hopefully direct TF regulation effects.
We also add prior-guidance to encourage P_k to recapitulate each sigma factor k’s known target genes as a penalty term during the optimization. 

The fitted P shows that genes that have annotated sigma factors mainly stay in their own programs, as the prior forces. The 2,035 unannotated genes spread over all seven programs.

As for W, most knockdowns barely move the sigma usage mixture. For the broad responders (TFs that have many indirect targets ranked at top), however, the sigma model shifts weight between its least-constrained programs (most inflated by genes that have no sigma annotation). So the model is using a free axis, rather than a biologically interpretable change in sigma usage.

## slide 9 Shifting sigma factor program usage can’t selectively remove false positives

We then looked at how incorporating sigma factors changed A and G. To our disappointment, average precision against RegulonDB didn’t improve much. 

We set out to explore why. Looking at how the absolute wald z of each TF-gene pair changes across the two modeling choices. Ideally, we would want the true regulatory pairs to have higher scores, and the other unannotated pairs to be repressed. We find that true regulatory pairs are less affected than the other unannotated pairs, but both change in both ways. This could partly be explained by our two-step modeling choice, where in the first step some true regulatory targets have already been captured into sigma factor program shifts and removed from TF regulatory modeling.

Moreover, many broad responses that we’re trying to exclude follow stress pathways such as ppGpp, which span genes of every sigma factor, so no shift in sigma-factor usage can separate them out. Separating them would need the pathways themselves, for example the measured knockdown signatures of stress regulators, rather than sigma-factor programs.

## slide 10 Main takeaways

Key findings
- Under constant TF activity assumptions, inferred regulatory effects in our model are equivalent to knockdown-induced log fold change, dominated by low-expression genes. 
- Accounting for statistical uncertainty substantially improves regulatory edge recovery (AP: 0.0095 → 0.057), slightly outperforming DESeq2 (0.047).
- Incorporating sigma factor programs provides little improvement in regulatory edge recovery (AP: 0.057 → 0.058).

Limitations
- Constant TF activity does not reflect downstream cascaded effects, but free lineage-specific TF activities are not identifiable by fitting expression alone.
- Incorporating known regulatory interactions as priors did not improve held-out prediction.

Next steps
- Introduce different biologically informed constraints on latent TF activities.
