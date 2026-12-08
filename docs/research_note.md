# Thirty Benchmarks, How Many Signals?

Independent analysis of redundancy, unique information and proxy coverage in AI benchmark scores · 2026-12-05 · Noa Haas

## Summary

Thirty frontier benchmarks mostly measure the same thing: a model that scores high on one usually scores high on the rest. Predicting a model's missing score on a specific benchmark from other, available scores of the model is informative only when the compared models' scores differ greatly, not for close calls, and is not advisable for brand-new models.

The data: 30 benchmarks and 207 model families released in 2025-26, from the Epoch AI Benchmarking Hub. A model family is one model with all its versions and settings (for example, its reasoning-effort levels) merged into a single entry.

### How much do benchmarks overlap, and what does each add?

The 30 benchmarks largely track one thing, overall model strength. Beyond it, only a few benchmark pairs share anything more, mostly versions of the same test. Five benchmarks measure something the rest cannot predict.

1. **Overlap is high and crosses categories.** Across 371 benchmark pairs and 207 model families released in 2025-26, the median rank correlation is 0.80. Category label hardly matters: benchmarks of a different capability category agree almost as much as same-category benchmarks (0.80 vs 0.86).
2. **Model release date explains only part of it; general capability explains most of it.** Controlling for model release date lowers the median correlation to 0.68. Controlling for general capability lowers it to 0.14, so among models with the same overall strength, the benchmarks hardly agree on who's better. In factor and principal-component analyses on the best-covered benchmarks, this one dimension accounts for 78-83% of the variation. Used for prediction across all 30 benchmarks, it explains 74% of the variation in scores hidden from the model, and adding more dimensions raises that only to 78%.
3. **Some distinct domains simply can't be filled with a proxy.** Creative Writing and GeoBench are barely predictable from the rest (held-out R² about 0.1). They also add almost nothing to predicting other benchmarks, which is expected for benchmarks measuring something separate.

### Can models be compared on benchmarks they were not all scored on?

Yes when the estimates are far apart, no when they are close. When two models' estimates are more than 15 points apart, the model estimated higher is actually higher 97% of the time (95% for brand-new models); when the estimates are within 5 points, only 63%. Across all comparisons 86% of estimated rankings are right, largely because many pairs are obviously far apart; the close calls evaluators care most about are where estimates are near chance. It also fails for brand-new models, whose uncertainty ranges are too narrow, and for the distinctive benchmarks.

The practical reading: estimated scores can triage which evaluations to run and flag large gaps between models. They should not replace running a benchmark, least of all a distinctive one, a safety-relevant one, or one on a model newer than the data.

## Questions

Model evaluations increasingly lean on large benchmark collections, but many times a model isn't scored on all of them. Some benchmarks are expensive, slow, private or simply newer than the model. Two risks follow. Correlated benchmarks can look like broad, independent evidence when they are not. And an estimated score can hide a weakness that running the benchmark would have exposed.

This note asks two questions:

1. **How much do benchmarks overlap, and what does each one add?** How many independent signals does a collection of 30 benchmarks carry, once you account for the fact that newer and stronger models win almost everywhere?
2. **Can models be compared on benchmarks they were not all scored on?** How accurately can missing scores be estimated from the observed ones, and where does that break down?

The analysis was set up so it could find that benchmarks measure distinct things. Correlation alone is never taken as proof that two benchmarks measure the same capability.

This builds on Epoch AI's published finding that benchmark rank correlations are about as high across domains as within them ([Epoch AI, benchmark correlations](https://epoch.ai/data-insights/benchmark-correlations)), and on Greg Burnham's principal-component analysis of the same data ([Epoch AI, Gradient Updates](https://epoch.ai/gradient-updates/benchmark-scores-general-capability-claudiness)). The sections on overlap and dimensions check those results on current data; the sections on unique information and proxy coverage extend them.

## Data and method

All benchmark scores in the main analysis come from the Epoch AI Benchmarking Hub download of 5 December 2026 ([epoch.ai/benchmarks](https://epoch.ai/benchmarks), CC BY 4.0). The out-of-sample section adds SecureBio's own biology scores; they are analysed separately and never pooled with Epoch scores.

**From raw files to a score matrix.** Of 92 files, 69 benchmarks with a clear accuracy-style score were loaded; the rest were left out for documented reasons (arena Elo, dollar outcomes, lower-is-better metrics, duplicates, fewer than 20 rows). Where a model had several rows on one benchmark (different harnesses or sources), the best score was kept, as in Epoch's own pipeline. Settings variants of one model, such as reasoning-effort levels, were merged into one model family using Epoch's model groups, again keeping the best score. This matters for honest validation: two effort levels of one model must never sit on both sides of a train/test split.

**The analysis cohort.** The full matrix is 529 model families × 69 benchmarks with 11% of cells observed, in two nearly disjoint eras (pre-2024 benchmarks on older models, and 2025-26 benchmarks on newer ones). The primary cohort keeps:

- model families released on or after 1 January 2025;
- benchmarks scored on at least 30 of those families;
- the newer version only, where Epoch marks a benchmark as superseded (two FrontierMath versions), so that two versions of one test do not count as two signals.

That gives **30 benchmarks × 207 model families, 38% of cells observed**, a median of 36 models per benchmark pair. Sensitivity cohorts use thresholds of 20 and 50 families and a mid-2024 start date. The pre-2024 benchmarks form a separate classic cohort. The inclusion table for all 69 benchmarks is in the repository (`benchmark_inclusion.csv`).

**Missing scores are never silently filled in.** Correlations use only models scored on both benchmarks, with the count reported for every pair; pairs with fewer than 10 are shown as missing. Prediction models are fitted on observed cells only, and every estimated score is labelled as estimated.

**Methods, in brief.**

- Correlation: Spearman rank correlation (Pearson as a check), with 1,000-sample bootstrap intervals.
- Adjusted correlation: partial rank correlation controlling for (a) release date and (b) a general-capability score fitted without the two benchmarks being compared, so the control is never built from the scores it is removing.
- Dimensions: exploratory factor analysis with parallel analysis on the largest complete block; principal components on the pairwise matrix; and a low-rank model fitted to the incomplete matrix, compared by error on hidden cells.
- Unique information and proxy accuracy: low-rank models, ridge regression and single-proxy regression, always scored on models or cells held out of fitting.

Every number below is regenerated by the code in the repository from the raw download, with fixed random seeds.

## How much benchmarks overlap

Nearly every benchmark pair ranks models the same way, and most of that agreement is one general-capability signal rather than shared specific skills.

Of the 435 pairs, 371 have at least 10 models in common. Their median Spearman correlation is 0.80; 72% exceed 0.7, and 94% have a 95% bootstrap interval above zero. Category barely matters: 0.86 for the 38 same-category pairs, 0.80 across categories. This matches Epoch's published pattern (0.79 within, 0.68 across, on 15-17 earlier benchmarks); recomputed with Epoch's filter on all 69 benchmarks and all models, the figures are 0.82 and 0.76.

**Is it just newer models winning everywhere?** Partly. Partial rank correlation controlling for release date lowers the median to 0.68: date explains some of the agreement, but most survives. Controlling for general capability instead lowers it to 0.14, and only 1% of pairs stay above 0.7. Figure 1 shows both views side by side.

![Figure 1. Raw and general-capability-adjusted rank correlations for 30 benchmarks](../outputs/figures/fig1_overlap.png)

*Figure 1. Left: raw rank correlations. Right: the same pairs after removing general capability. × marks pairs with fewer than 10 shared models.*

**Category is hidden by general capability, not absent.** On raw scores, same-category pairs agree only slightly more than other pairs (0.86 vs 0.80). After removing general capability, little agreement is left, but what remains sits mostly within categories: 0.33 for same-category pairs against 0.13 for the rest (Figure 1b). A permutation test that shuffles category labels across benchmarks, keeping the dependence between pairs that share a benchmark, puts this gap well outside chance (p < 0.001; the raw gap gives p = 0.009). So capability categories do carry some specific signal; it is just small next to overall model strength.

![Figure 1b. Same-category and different-category benchmark pairs, raw and after each adjustment](../outputs/figures/fig1b_category.png)

*Figure 1b. Each dot is one benchmark pair; black bars are medians. Removing general capability lowers both groups, but same-category pairs keep more of their agreement.*

These results hold across cohort definitions:

| Cohort | Benchmarks | Model families | Median models per pair | Raw | Release date removed | General capability removed |
| --- | --- | --- | --- | --- | --- | --- |
| Primary (2025-26, 30+ models) | 30 | 207 | 36 | 0.80 | 0.68 | 0.14 |
| Stricter (50+ models) | 18 | 196 | 66 | 0.84 | 0.73 | 0.15 |
| Looser (20+ models) | 40 | 211 | 24 | 0.78 | 0.65 | 0.13 |
| From mid-2024 | 35 | 246 | 32 | 0.82 | 0.67 | 0.15 |
| Classic era (pre-2024 benchmarks and models) | 11 | 91 | 31 | 0.73 | 0.76 | 0.22 |

All values are median Spearman correlations. Pearson correlations run slightly lower (0.74 in the primary cohort), consistent with ceiling and floor effects that rank correlation tolerates. In the classic era, removing release date does not lower the correlations, which suggests model scale, not date, drove that era's differences.

**What is left after general capability: a few small families, most of them unstable.** Clustering the adjusted correlations and re-running it on 100 bootstrap resamples of models, only four pairings recur in most resamples:

| Pair | Correlation after removing general capability | Together in resamples |
| --- | --- | --- |
| ARC-AGI and ARC-AGI-2 | 0.84 | 96% |
| FrontierMath Tiers 1-3 and Tier 4 | 0.89 | 71% |
| MATH Level 5 and OTIS Mock AIME | 0.67 | 69% |
| FrontierMath Tier 4 and Furniture Assembly | 0.64 | 67% |

The first three are versions or close relatives of the same test, which is the expected place for shared specific variance. Other apparent families (puzzle benchmarks; knowledge benchmarks such as SimpleQA Verified, HLE and GeoBench) appear in fewer than half of resamples. Overall agreement between the full-data clustering and resampled clusterings is low (median adjusted Rand index 0.27), so clusters beyond these pairs are not presented as findings.

## How many dimensions?

Three different methods agree: one dimension carries most of the shared variation, and a second or third adds little.

| Analysis | Data used | Share explained by one dimension | Evidence for more |
| --- | --- | --- | --- |
| Factor analysis, largest complete block | 12 benchmarks × 43 models, every score observed | 78% (first eigenvalue 9.4 of 12) | Parallel analysis keeps 1 factor; 499 of 500 bootstrap resamples agree |
| Principal components, pairwise correlations | 18 best-covered benchmarks | 83% | Second component 4%, below the random-data threshold |
| Low-rank model, incomplete matrix | All 30 benchmarks, 207 models | Held-out R² 0.74 | Held-out R² 0.77 with 2 dimensions, 0.78 with 3, no gain beyond |

The complete block holds the most-run benchmarks: GPQA Diamond, OTIS Mock AIME, DTBench, LMCA, CritPt, SciCode, Mystery Game Puzzles, Chess Puzzles, SimpleQA Verified, both FrontierMath tiers and ProofBench. Its one-factor loadings range from 0.78 (SimpleQA Verified) to 0.95 (LMCA). Scores were rank-transformed to a normal scale before fitting, so ceiling and floor effects do not drive the result; raw standardized scores give the same answer (76%, one factor).

A two-factor solution separates knowledge-heavy benchmarks (GPQA Diamond, SimpleQA Verified, DTBench) from math and proof benchmarks. It is not a valid solution here: two loadings exceed 1 and parallel analysis does not support it. It is reported as a hint, not a finding.

The low-rank cross-validation is the most relevant test, because it uses every observed score and asks whether a dimension helps predict scores the model never saw. Dimensions 2 and 3 cut held-out error by about 9% relative to one dimension; that is real but small. These shares are higher than Epoch's estimate of about half the variance for the full benchmark set, plausibly because this cohort is restricted to recent models and recent benchmarks.

## What each benchmark adds

The benchmarks that measure something different are not the ones that help predict the rest. Figure 2 shows two separate measures side by side:

- **Distinctiveness:** how much of a benchmark's variation the shared dimension fails to predict, on scores hidden during fitting (1 − held-out R²).
- **Incremental predictive value:** how much worse the other 29 benchmarks are predicted when this one is removed from the data, on exactly the same hidden scores.

![Figure 2. Distinctiveness and incremental predictive value of each benchmark](../outputs/figures/fig2_unique_information.png)

*Figure 2. Left: share of each benchmark's variation the shared dimension does not predict. Right: added error on the other 29 benchmarks when it is removed. Lines are 95% bootstrap intervals over models.*

The median benchmark is 75% predictable from the shared dimension. Five stand out as distinctive: Creative Writing (held-out R² 0.12), GeoBench (0.10), MirrorCode (0.36), Fiction.LiveBench (0.43) and SWE-bench Verified (0.43). LMCA (0.94), FrontierMath Tiers 1-3 (0.87) and HLE (0.86) are the most predictable.

Incremental value is small for every benchmark: removing any single one raises the error on the others by at most 0.03 standard deviations. The only clear contributors are OTIS Mock AIME (+0.028 SD, 95% interval 0.009 to 0.050), GPQA Diamond (+0.014) and DTBench (+0.008). Those are the three most widely run benchmarks, scored on 134 to 162 model families. Their value is as bridges that link many models, not as measures of a separate skill. On the complete 12-benchmark block, ridge regression gives the same picture: dropping any one predictor changes the average error on the others by at most 0.2 percentage points.

| Pattern | Benchmarks | Reading |
| --- | --- | --- |
| Predictable and adds little | Most of the 30, e.g. LMCA, both FrontierMath tiers, HLE, ARC-AGI-2 | Largely redundant with the rest for ranking models; may still matter for absolute thresholds |
| Distinctive but adds little | Creative Writing, GeoBench, MirrorCode, Fiction.LiveBench, SWE-bench Verified | A separate skill, noisy scoring or too few models; cannot be inferred from proxies |
| Predictable and adds value | OTIS Mock AIME, GPQA Diamond, DTBench | Bridges: high coverage ties models together |
| Distinctive and adds value | None found |  |

High distinctiveness is not automatically good. Creative Writing is scored by an LLM judge on a narrow 0.60-0.86 range, and GeoBench and SWE-bench Verified have 31-36 models each, so wide intervals and scoring noise are plausible explanations alongside a genuinely separate skill. The data here cannot tell those apart; repeated runs or item-level data would.

## Comparing models on different benchmarks

A few observed scores recover most of what can be recovered, but errors stay large for single benchmarks, grow for new models, and the uncertainty ranges become too narrow exactly where they matter most.

**Test design.** The 110 model families with at least 10 of the 30 benchmarks served as test models. For each, m scores were kept (m = 1, 2, 3, 5 or 8), the rest hidden, and the hidden ones predicted from the other models. Hidden scores were never used for fitting, standardizing or calibrating. Four missingness scenarios were simulated; they are assumptions about how gaps arise, not evidence that real gaps arise that way.

| Scenario | What is held out | Error with 3 observed (pts) | 80% range contains truth |
| --- | --- | --- | --- |
| Random gaps | Random benchmarks, 5 folds × 5 repeats | 8.2 (benchmark average: 17.0) | 79% |
| Unseen developer | All OpenAI, Anthropic or Google DeepMind models; trained on the others | 8.9 (19.0) | 75% |
| Old tests to new tests | Benchmarks released from late 2025, predicted from those released before mid-2025 | 9.8 (17.4) | 78% |
| Newest models | Models released Jul-Dec 2026; trained only on earlier models | 9.6 (23.5) | 70% |

Errors are mean absolute differences in percentage points, from the one-factor low-rank model; the old-to-new row uses all of a model's older benchmarks rather than 3.

**Diminishing returns after about three benchmarks.** With random gaps, error falls from 10.4 points with one observed benchmark to 8.2 with three and 7.3 with eight (Figure 3). With a single benchmark, the best correlated proxy is slightly better (9.1 points); from three onward the low-rank model is best. Ridge regression gets worse as more benchmarks are observed, because it needs training models scored on every predictor and the target: at m = 8 it has too few such models for 63% of predictions. Choosing the observed set to be the most central benchmarks, or one from each family, did not beat a random choice (8.7 vs 8.2 points at m = 3). All estimates are capped at the possible 0-100% range.

![Figure 3. Prediction error by number of observed benchmarks, across missingness scenarios, and interval coverage](../outputs/figures/fig3_proxy_coverage.png)

*Figure 3. Average error on hidden scores as more benchmarks are observed, under three scenarios (A-C), and how often the 80% range contains the true score (D).*

**The uncertainty ranges are honest only for models like the training data.** Ranges were calibrated on training models given the same treatment as test models, and hit their 80% target for random gaps. For held-out developers they cover 75%; for the newest models, 70%. A held-out developer's scores are also underestimated on average by 1.1 to 2.6 points. New models are not just harder to predict; they are harder in a way the model does not know.

**Ranking two models that took different tests (Figure 4).** Each test model was given 3 random benchmarks, so two models usually shared none, and both were estimated on a benchmark neither had. Figure 4 plots how often the model estimated higher was actually higher (rank estimation accuracy) against how far apart the two estimates were (estimation delta), which is what a reader holding two estimates can see. When the estimates were more than 15 points apart (46% of comparisons), the model estimated higher was actually higher 97% of the time (95% interval 96-98%). For estimates 5-15 points apart (33%) it was 85%, and for estimates within 5 points (21%) only 63%; across all comparisons, 86%. Accuracy reaches 9 in 10 at a delta of about 13 points. For the newest models, two of them both estimated only from older ones, the figures were 95%, 80% and 60%, and 9 in 10 needs a delta of about 18 points. When one of the two models was actually measured and only the other estimated, accuracy is almost the same: 98%, 87% and 64% (newest models 95%, 81% and 61%). A brand-new model's estimate against an older model's measured score is the easiest case: 99%, 89% and 66%, 92% overall, and 9 in 10 from a delta of about 10 points. Grouped instead by the true gap, which no reader would know in advance, accuracy is 95%, 85% and 66%. Tied estimates (possible because estimates are capped at 0-100%) count as a coin flip. Intervals are bootstrap intervals over models, because the same model appears in many comparisons.

![Figure 4. Rank estimation accuracy against estimation delta for typical models, brand-new models, and brand-new against older measured models](../outputs/figures/fig4_plain_language.png)

*Figure 4. **Rank estimation accuracy (how often the model estimated higher was actually higher) against estimation delta (the gap between the two estimates). Grey bars: how common each delta is among typical models; the last bar pools every delta over 28 points. Shading marks close calls (under 5 points) and large gaps (over 15). **The version of the result written for non-specialist readers.*

**Where proxies fail.** With 3 observed benchmarks, the hidden scores of Creative Writing, GeoBench and MirrorCode are predicted with only 10-30% less squared error than the benchmark average gives. These are the distinctive benchmarks from the previous section; a proxy cannot reveal a capability the observed benchmarks do not measure.

## Out-of-sample test on SecureBio's biology benchmarks

General capability measured on Epoch's benchmarks predicts SecureBio's virology benchmark well: held-out R² 0.83, an average miss of 3.1 points, against 8.8 points for a benchmark-average guess. The other biology tests are somewhat less predictable, and the misses that matter most are underestimates.

**Data.** SecureBio runs its own biology benchmarks, whose questions are not public, and reports the results on its [AI Benchmarks dashboard](https://securebio.org/benchmarks/). Scores for the Virology Capabilities Test (VCT), Human Pathogen Capabilities Test (HPCT), Molecular Biology Capabilities Test (MBCT), World-Class Biology (WCB) and the Bio Capabilities Index were read from the dashboard on 7 December 2026, checked against the page, and matched by hand to 91 of the 207 Epoch model families. None of these benchmarks is in the Epoch data and SecureBio runs its own evaluations. The index does include biology subsets of GPQA and Humanity's Last Exam, which share content with two Epoch predictors (GPQA Diamond and HLE); the effect of that overlap is checked below.

**Refusals.** SecureBio scores accuracy on the questions a model answers. A model that refuses most questions therefore gets a score from a small, selected subset; on HPCT, one model scores 92% with 94% refused and another 0% with 100% refused. Scores with more than 25% of questions refused are excluded (5 of 56 on VCT, 23 of 84 on HPCT). Results at 10% and 50% thresholds are similar.

**Method.** Each SecureBio measure was added to the Epoch matrix as a 31st column, and the test is leave-one-model-out. For each model, its SecureBio score was hidden and the one-factor model refitted, so the model's biology score is predicted from its Epoch scores using a relationship fitted only on other models with measured biology scores. The 80% ranges come from the leave-one-out errors of the other models.

**Overlapping content.** Removing GPQA Diamond and HLE from the predictors barely changes the results: held-out R² for the Bio Capabilities Index moves from 0.81 to 0.82 (80 models), for VCT from 0.83 to 0.83, and for the other three measures by at most 0.02 (Human Pathogens, 0.69 to 0.67). The association does not depend on those two benchmarks.

**Baselines.** Newer models score higher on almost every benchmark, so release date is the obvious simple explanation for any good prediction. Each measure is therefore also predicted from release date alone, with the same leave-one-model-out design (table below). A domain-relevant predictor does no better either: on the models with a GPQA Diamond score, GPQA Diamond alone predicted every SecureBio measure less well than general capability (for VCT, R² 0.77 against 0.83 on 44 models; for WCB, 0.60 against 0.73), and adding it to general capability changed R² by between -0.03 and +0.01. A model's strength across 30 varied benchmarks says more about its virology score than its score on a science test does.

| SecureBio measure | Models | Held-out R² (95% interval) | From release date only | Average miss (pts) | 80% range contains truth |
| --- | --- | --- | --- | --- | --- |
| Virology (VCT) | 51 | 0.83 (0.71-0.92) | 0.47 | 3.1 | 78% |
| Bio Capabilities Index | 81 | 0.81 (0.74-0.86) | 0.50 | 9.9 index pts | 78% |
| World-Class Biology (WCB) | 61 | 0.74 (0.63-0.84) | 0.32 | 4.5 | 77% |
| Human Pathogens (HPCT) | 61 | 0.69 (0.53-0.81) | 0.41 | 4.2 | 77% |
| Molecular Biology (MBCT) | 79 | 0.64 (0.46-0.75) | 0.31 | 3.4 | 77% |

**Reading the results.**

- **Virology knowledge mostly tracks general capability.** VCT is about as predictable as the most predictable Epoch benchmarks, and far more predictable than release date alone would suggest. The cross-validation designs differ slightly (whole models held out here, single scores in the earlier sections), so the comparison is approximate.
- **Molecular biology and human pathogens carry more specific signal.** About a third of their variation is not predicted by general capability.
- **The largest misses are informative.** Two of the biggest overestimates look like evaluation artefacts rather than capability: Gemini 2.5 Pro (May 2025 preview) has an unusually wide SecureBio interval on VCT, and GPT-4.5 scores 4% on WCB from only 4 runs. A large gap between a proxy and a measurement is a useful flag to recheck the run.
- **Underestimates are the safety-relevant failure.** Several models score well above their prediction, including the open-weight Gemma 4 31B on VCT (41% measured vs 34% predicted) and GLM-5.2 on HPCT (65% vs 56%). Here a higher score means more potential for misuse, so a proxy would have made these models look safer than they are.
- **Newest models.** Fitted only on models released before July 2026 and applied to later ones, VCT predictions stay close (average miss 2.0 points, 16 models), but HPCT and WCB rankings among new models are weaker (R² 0.26 and 0.35), partly because scores among recent models fall in a narrow range.

The result supports the main conclusion from the other side: a general-capability estimate gives a usable first guess even on a specialised, private biosecurity benchmark, but it misses individual models by 5 points or more for 16-34% of models, depending on the benchmark, and sometimes in the direction that matters for safety. It can prioritise which models to evaluate; it cannot replace the evaluation.

![Figure 5. SecureBio biology benchmarks predicted from Epoch benchmark scores](../outputs/figures/fig5_securebio_out_of_sample.png)

*Figure 5. Left: each model's VCT score predicted from its Epoch scores alone against SecureBio's measurement. Right: share of variation predicted for each SecureBio measure, compared with release date alone.*

## Limitations and implications

**Limitations.**

- **Associations only.** A shared dimension describes how scores co-vary across these models. It does not show that one underlying capability causes them, and it may partly reflect labs improving on many benchmarks at once.
- **Who gets evaluated is not random.** Strong, prominent models are scored on more benchmarks; open-weight and smaller models on fewer. Correlations are computed on whichever models have both scores, so each pair describes a slightly different population.
- **Sample sizes are modest.** The median pair rests on 36 models, and a typical 95% interval for one correlation spans 0.29. Statements about individual pairs are weaker than statements about the collection.
- **Best-score aggregation.** Keeping each model's best result across harnesses and effort levels favours scaffolds that work; a different rule could change individual scores.
- **Controlling for general capability can remove real signal.** The general-capability score is itself built from benchmarks, so residual correlations are a lens on what is left, not a clean estimate of separate skills.
- **Simulated gaps.** Proxy accuracy was measured under assumed missingness patterns; real gaps (who decides to run what) may be harder.
- **Scores only.** Item-level data could separate a distinct skill from scoring noise, which aggregate scores cannot.

**Implications for benchmark design and reporting.**

1. **Report how much a collection agrees beyond general capability, not the number of benchmarks.** Thirty benchmarks behave closer to one strong signal plus a few weak ones.
2. **Treat distinctive benchmarks as must-run.** Creative Writing, GeoBench, MirrorCode, Fiction.LiveBench and SWE-bench Verified cannot be filled in from the others, so leaving them out leaves a real gap.
3. **Keep a few bridge benchmarks running on every model.** Widely run benchmarks such as GPQA Diamond and OTIS Mock AIME are what make cross-model comparison possible, even after they stop separating frontier models.
4. **Label every estimated score and widen its range for new models.** Proxy estimates can triage what to run next and flag large gaps, but their stated uncertainty is too narrow for the newest models. They should never be used to claim that an untested model passes a safety-relevant threshold.

## Reproducibility and authorship

**Code and data.** Repository: [github.com/noahaaas/benchmark-signals](https://github.com/noahaaas/benchmark-signals). `run_all.sh` rebuilds every table and figure from the raw Epoch download (Python 3.13, pandas, NumPy, SciPy, scikit-learn, statsmodels, factor_analyzer; versions pinned in `requirements.txt`; fixed seeds). Machine-readable outputs include the cleaned score matrix, benchmark inclusion table, pairwise correlation and sample-size matrices, factor loadings, per-benchmark uniqueness and incremental-value estimates, and every held-out prediction.

**Authorship.** Noa Haas designed the study, chose the methods and checks, and interpreted the results. The code and first drafts of the text were written with an AI assistant (Claude) under her direction.

**Sources.**

- [Epoch AI, Capabilities & benchmarking (data download, 5 Dec 2026)](https://epoch.ai/benchmarks)
- [Epoch AI, Benchmark correlations (data insight)](https://epoch.ai/data-insights/benchmark-correlations)
- [Greg Burnham, Benchmark Scores = General Capability + Claudiness](https://epoch.ai/gradient-updates/benchmark-scores-general-capability-claudiness)
- [Ho et al., A Rosetta Stone for AI Benchmarks](https://arxiv.org/abs/2512.00193)
- [Sha and Zhao, BenchScope: How Many Independent Signals Does Your Benchmark Provide?](https://arxiv.org/abs/2603.29357)
- [SecureBio, AI Benchmarks dashboard (scores retrieved 7 Dec 2026)](https://securebio.org/benchmarks/)

---
*Exported from the research note on 8 December 2026. Figures are the PNGs in `outputs/figures/`.*
