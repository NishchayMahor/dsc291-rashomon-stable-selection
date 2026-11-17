# Research brief: stability-aware selection in the Rashomon set

Last checked: 2026-11-17. Venues, links and dataset IDs below were verified against primary sources (details in NOTES.md). Anything not verified is marked.

## The problem
On many tabular tasks, lots of different sparse models reach almost the same accuracy. This collection is the Rashomon set. These models often disagree on individual people, and retraining the same model on slightly different data also flips individual predictions. Today we usually pick the most accurate member, which ignores how arbitrary its individual decisions are. This project asks: if we pick the member that is most stable under retraining, how much individual-level arbitrariness goes away, and does it cost any accuracy?

## What is known
- **Rudin 2019** (Nature Machine Intelligence). Argues that for high-stakes decisions an interpretable model is often as accurate as a black box, so we should use one instead of explaining a black box. Sets up our constraint: the output must be one sparse model.
- **Lipton 2016** (ICML WHI workshop; ACM Queue 2018). Shows "interpretability" covers several different properties. Our angle: stability is another property, separate from transparency.
- **Marx, Calmon, Ustun 2020** (ICML). Defines predictive multiplicity with two measures: ambiguity (share of people whose prediction changes under some good model) and discrepancy (max share that any single good model changes). Computes them exactly for linear models with mixed-integer programming and shows that sampling models underestimates them.
- **Semenova, Rudin, Parr 2022** (FAccT). Introduces the Rashomon ratio and shows that when it is large, simple models tend to perform as well as complex ones. Explains why big Rashomon sets are common on tabular data.
- **Xin et al. 2022, TreeFARMS** (NeurIPS). Enumerates every sparse decision tree whose regularized objective is within a bound of the optimum. Gives an exact candidate pool for trees instead of a sample.
- **Black, Raghavan, Barocas 2022** (FAccT). A conceptual paper: multiplicity is both a risk (arbitrary decisions) and an opportunity (room to choose for other goals such as fairness).
- **Black, Leino, Fredrikson 2022** (ICLR). Selective ensembles: train several models, predict only when they agree enough, abstain otherwise. Gives provable consistency but outputs an ensemble with abstentions, not one sparse model.
- **Hsu, Calmon 2022** (NeurIPS) and **Watson-Daniels, Parkes, Ustun 2023** (AAAI). Extend multiplicity measurement to probabilistic outputs (Rashomon capacity; score ranges per person). Useful as alternative stability scores.
- **Cooper et al. 2024** (AAAI). Shows that much apparent unfairness can be variance across retrains, and proposes abstaining on high-variance people. Strong competitor view: maybe arbitrariness comes from the data, not the model choice.
- **Rudin et al. 2024** (ICML). Position paper: a large Rashomon set lets users choose a model meeting extra goals. Does not give a stability criterion.
- **Pawelczyk et al. 2020** (UAI) and **Ustun, Spangher, Liu 2019** (FAT*). Recourse (what a person can change to flip a decision) can be invalidated by switching to another good model. Basis for hypothesis H3.
- **D'Amour et al. 2022** (JMLR). Underspecification: pipelines with equal test accuracy behave differently off-distribution. Supports using more than accuracy to choose.

### Recent work worth knowing (2023 to 2026, verified)
- **Long, Hsu, Alghamdi, Calmon 2023**, "Individual Arbitrariness and Group Fairness" (NeurIPS 2023 spotlight; arXiv 2306.09425 under the title "Arbitrariness Lies Beyond the Fairness-Accuracy Frontier"). Shows fairness interventions can increase multiplicity while group metrics look good, and proposes an ensemble fix. Matters because our fairness-constrained selection rule could hit the same trap; report multiplicity next to fairness.
- **Semenova, Chen, Parr, Rudin 2023**, "A Path to Simpler Models Starts With Noise" (NeurIPS 2023). Argues label noise makes Rashomon sets larger. Matters for H1: if the set is big because of noise, member stability may be uniformly poor.
- **Donnelly, Katta, Rudin, Browne 2023**, "The Rashomon Importance Distribution" (NeurIPS 2023 spotlight). Combines Rashomon sets with bootstrap resampling to get variable importance that is stable across data draws. Closest method to ours (Rashomon set times bootstrap), but for importance, not for choosing a model.
- **Hsu et al. 2024**, "Dropout-Based Rashomon Set Exploration" (ICLR 2024). Cheap way to sample the Rashomon set; abstract says it also supports mitigation through model selection. Check what selection rule they use before claiming novelty.
- **Watson-Daniels et al. 2024**, "Predictive Churn with the Set of Good Models" (arXiv 2402.07745, venue unverified). Links Rashomon-set multiplicity to churn (prediction changes after a model update). Our retrain flip rate is a form of churn, so this is the closest conceptual neighbor; read it first.
- **Haghighat, Anahideh, Rudin 2026**, "Resolving Predictive Multiplicity for the Rashomon Set" (AAAI 2026). Reduces disagreement inside the set (outlier correction, local patching, pairwise reconciliation) and distills the result into one interpretable model. A direct competitor and a good baseline: they change predictions, we only choose a member.

## The gap
Measurement papers (Marx, Hsu, Watson-Daniels) quantify multiplicity. Fix papers either give up the single model (selective ensembles, Cooper et al. abstention, Long et al. ensembles) or modify predictions (Haghighat et al.). Rudin et al. 2024 say "choose within the set" but give no stability rule. Nobody we found tests the simplest option: keep one unmodified sparse member, choose it by retraining stability, and measure how much individual arbitrariness that removes. Still check Hsu et al. 2024 and Watson-Daniels et al. 2024 closely before writing the novelty claim.

## Open-source code (GitHub links verified 2026-11-17)
- TreeFARMS (exact Rashomon set of sparse trees): https://github.com/ubc-systopia/treeFarms, on PyPI as `treefarms` (0.2.4). API notes in NOTES.md.
- GOSDT with guesses (single optimal sparse tree, same group): https://github.com/ubc-systopia/gosdt-guesses
- TimberTrek (browser tool to explore TreeFARMS output): https://github.com/poloclub/timbertrek
- pmtools (Marx et al. ambiguity/discrepancy; needs CPLEX): https://github.com/charliemarx/pmtools
- Rashomon capacity (Hsu, Calmon): https://github.com/HsiangHsu/rashomon-capacity
- actionable-recourse (Ustun et al.; for H3): https://github.com/ustunb/actionable-recourse
- Not found: public code for selective ensembles; the RID repo link in the Donnelly et al. abstract returned 404.

## Datasets
- COMPAS (ProPublica): https://github.com/propublica/compas-analysis
- FICO HELOC: original at https://community.fico.com/s/explainable-machine-learning-challenge (registration; page not machine-checkable). Use OpenML 46932 (https://www.openml.org/d/46932, 10,459 rows) or 45554 (https://www.openml.org/d/45554, cleaned, 9,871 rows). Not 45023 (balanced benchmark version).
- Adult (UCI): https://archive.ics.uci.edu/dataset/2/adult
- German credit (UCI Statlog): https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## First experiments (weeks 1 and 2)
1. **Is there spread at all (H1)?** Run `src/run_baseline.py` on COMPAS with eps = 0.01 and 10 refits. For every Rashomon member, plot validation accuracy against retrain flip rate. Report max/min flip rate over 10 outer splits. If the spread is under 1.5x, stop and rethink before anything else.
2. **Does selection on validation carry over to test (H2)?** Pick the most stable member on validation, then measure its flip rate on test with fresh refit seeds. Compare with the max-accuracy and random members. Report the relative reduction with a 95% bootstrap CI. Repeat with R = 5, 10, 20 refits to see if the ranking is stable.
3. **Exact tree pool.** Install `treefarms`, binarize COMPAS, enumerate trees with `depth_budget` 3 to 4 and `regularization` around 0.01 to 0.02, keep trees within 1 point of the best on validation, and count them. Then define tree stability: re-enumerate on a few bootstraps and check which trees reappear (match by structure), or refit a tree's exact split structure on each bootstrap. Write the definition down before looking at test numbers.

## Key risks
- **No spread.** If all members are about equally unstable (plausible given Semenova et al. 2023 and Cooper et al. 2024), selection cannot help. That is still a reportable negative result.
- **Selection noise.** With few refits, the "most stable" pick may just be lucky. Use nested splits and enough refits.
- **Defining stability for TreeFARMS trees.** Enumerated trees have no hyperparameter "spec" to refit, so the stability score needs a new definition (see experiment 3).
- **TreeFARMS cost.** Set size grows exponentially in the Rashomon bound, and run time grows when regularization is small or depth is unlimited (per its README).
- **eps mismatch.** TreeFARMS bounds the regularized training objective, not validation accuracy. Filter on validation afterwards.
- **Sampling bias.** The sampled pool underestimates the true set (Marx et al. 2020). Report results for both pools.
- **Labels.** COMPAS labels are rearrest, not crime; fairness numbers inherit that.
- **Novelty.** Hsu et al. 2024 and Haghighat et al. 2026 also touch selection or reconciliation inside the set. Read both before claiming the gap.

References with verified venues are in `references.bib`.
