# Choosing Among Equally Good Models: Stability-Aware Selection in the Rashomon Set

> **Starter code for a DSC 291 course project** (Interpretable Machine Learning, UC San Diego, Fall 2026).
> We built this after presenting Lipton, *The Mythos of Model Interpretability* (2016), and Rudin, *Stop Explaining Black Box Machine Learning Models for High Stakes Decisions* (2019), in class on Nov 19, 2026.
> It gives you a research question, a consolidated and checked reading list ([RESEARCH.md](RESEARCH.md)), and a baseline that runs end to end in about 30 seconds, so a project can start from experiments instead of setup. Fork it, change the question, make it yours.

> **Critical review code.** The [`critical-review/`](critical-review/) folder holds the experiments behind my DSC 291 critical review of Rudin (2019): the presentation's experiments and three follow-ups, one of which (stability-aware selection on COMPAS) is a first test of this project's question.

## Quickstart
Python 3.10 to 3.12.
```bash
git clone https://github.com/NishchayMahor/dsc291-rashomon-stable-selection.git
cd dsc291-rashomon-stable-selection
pip install -r requirements.txt
python src/run_baseline.py
```
Data is downloaded on the first run (no account needed).

| File | What it is |
|---|---|
| `README.md` | Question, motivation, hypotheses, method, plan (this page) |
| `RESEARCH.md` | Consolidated literature: what is known, the gap, code to reuse, first experiments |
| `NOTES.md` | Open design choices and what has and has not been verified |
| `references.bib` | BibTeX for every paper cited |
| `src/run_baseline.py` | The runnable baseline |

## Research question
When many sparse models are equally accurate (the Rashomon set), can we pick one by **retraining stability** (and recourse consistency) instead of by accuracy, and how much individual-level arbitrariness does that remove at no accuracy cost?

## Motivation
- **Rudin (2019)** argues that for high-stakes decisions an accurate interpretable model usually exists, so we should use it. **Rudin et al. (2024)** go further: the Rashomon set is large, and that is good news, because the user can loop over it and pick a model that meets extra constraints. Neither says *which* model to pick or how to justify the pick to a person whose outcome depends on it.
- **Lipton (2016)** warns that "interpretable" is not one property. Our results show stability is a separate axis from transparency:
  - On COMPAS, 27 sparse models within 1 accuracy point (chosen on validation) give **24.3% of held-out defendants** a different prediction from at least one of them (ambiguity, Marx et al. 2020).
  - Plain bootstrap retraining with fixed hyperparameters flips **45.9%** of people at least once under XGBoost, **24.1%** under sparse L1 logistic, and **59.5%** under a depth-3 tree.
  - So "use an interpretable model" does not settle arbitrariness, and "use a tree" can make it worse.
- If within-set models differ a lot in stability, then accuracy-only selection is leaving a free improvement on the table. That is the claim this project tests.

## Related work
Titles, authors and links checked 2026-11-10; venues and years checked 2026-11-17 against arXiv metadata, PMLR, JMLR, OpenReview and Crossref (details in NOTES.md). See RESEARCH.md for what each paper shows and for newer work.
1. Lipton, *The Mythos of Model Interpretability*, ICML Workshop on Human Interpretability in ML (WHI) 2016; journal versions in ACM Queue 2018 and Communications of the ACM 2018. https://arxiv.org/abs/1606.03490
2. Rudin, *Stop Explaining Black Box ML Models for High Stakes Decisions*, Nature MI 2019. https://arxiv.org/abs/1811.10154
3. Marx, Calmon, Ustun, *Predictive Multiplicity in Classification*, ICML 2020. https://arxiv.org/abs/1909.06677 (ambiguity / discrepancy; MIP-based exact set; sampling underestimates multiplicity)
4. Semenova, Rudin, Parr, *On the Existence of Simpler ML Models* (Rashomon ratio), FAccT 2022. https://arxiv.org/abs/1908.01755
5. Xin et al., *Exploring the Whole Rashomon Set of Sparse Decision Trees* (TreeFARMS), NeurIPS 2022. https://arxiv.org/abs/2209.08040
6. Black, Raghavan, Barocas, *Model Multiplicity: Opportunities, Concerns, and Solutions*, FAccT 2022. https://doi.org/10.1145/3531146.3533149
7. Black, Leino, Fredrikson, *Selective Ensembles for Consistent Predictions*, ICLR 2022. https://arxiv.org/abs/2111.08230
8. Rudin et al., *Amazing Things Come From Having Many Good Models*, ICML 2024 (spotlight). https://arxiv.org/abs/2407.04846
9. Hsu, Calmon, *Rashomon Capacity*, NeurIPS 2022. https://arxiv.org/abs/2206.01295
10. Watson-Daniels, Parkes, Ustun, *Predictive Multiplicity in Probabilistic Classification*, AAAI 2023. https://arxiv.org/abs/2206.01131
11. Pawelczyk, Broelemann, Kasneci, *On Counterfactual Explanations under Predictive Multiplicity*, UAI 2020. https://arxiv.org/abs/2006.13132
12. Ustun, Spangher, Liu, *Actionable Recourse in Linear Classification*, FAT* 2019. https://arxiv.org/abs/1809.06514
13. D'Amour et al., *Underspecification Presents Challenges for Credibility in Modern ML*, JMLR 23, 2022 (arXiv 2020). https://arxiv.org/abs/2011.03395
14. Cooper et al., *Arbitrariness and Social Prediction: The Confounding Role of Variance in Fair Classification*, AAAI 2024. https://arxiv.org/abs/2301.11562

Gap: refs 3, 9, 10 measure multiplicity; 7 and 14 fix it by ensembling/abstaining, which gives up the single sparse model Rudin asks for; 8 proposes choosing within the set but gives no stability criterion. We select **one** sparse model by stability.

## Hypotheses (falsifiable)
- **H1.** Within a 1-point Rashomon set, members' retrain flip rates vary by at least 2x (max/min). *False if* the spread is under 1.5x on all datasets.
- **H2.** Selecting the most stable member (on validation) reduces test retrain flip rate by at least 25% relative to the max-accuracy member, with test accuracy within eps. *False if* the reduction is under 10% or accuracy drops by more than eps on 2 of 3 datasets.
- **H3.** Stability-selected models also have lower recourse inconsistency (a person's recourse under the chosen model stays valid under retrains). *False if* no correlation (|rho| < 0.2) between retrain stability and recourse validity across set members.
- **H4.** The gain is larger for trees than for L1 logistic (trees are less stable in our retraining test). *False if* reversed.

## Method
1. Build the eps-Rashomon set on validation: (a) sampling (random feature subsets, depths, bootstraps; the recipe from our talk, slide 12), (b) TreeFARMS enumeration for exact sparse trees.
2. For each member, score retraining stability: refit its spec on R bootstraps of train; instability = disagreement with the original on validation. (Optional variant: Rashomon-capacity style score.)
3. Score recourse consistency for linear members (Ustun et al. 2019 actionable sets; flip-cost under refits).
4. Selection rules: max accuracy, min instability, min instability subject to fairness gap, random member, and the selective-ensemble baseline.
5. Evaluate on held-out test with fresh retrain seeds; repeat over 10 outer splits; report means and 95% bootstrap CIs.

## Datasets (open)
- COMPAS two-year recidivism (ProPublica): https://github.com/propublica/compas-analysis (local copy in `../../experiments/data/`)
- FICO HELOC (Explainable ML Challenge): https://community.fico.com/s/explainable-machine-learning-challenge (registration required). OpenML mirrors, checked 2026-11-17: data_id 45554 "FICO-HELOC-cleaned" (9,871 rows; rows that were all `-9` removed; has missing values) or data_id 46932 "heloc" v3 (10,459 rows, TabArena curation). Avoid data_id 45023 for the main results: it is HELOC as transformed for the tabular-benchmark repo (github.com/LeoGrin/tabular-benchmark), with 10,000 rows, exactly 5,000 per class and 22 predictors, so it is not the original data. See NOTES.md.
- Adult income (UCI): https://archive.ics.uci.edu/dataset/2/adult
- German credit (UCI Statlog): https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## Evaluation metrics
Test accuracy; retrain flip rate (share flipping at least once over R refits); mean pairwise retrain disagreement; set ambiguity / discrepancy (Marx et al.); recourse validity under refits; flip rate by race/sex group.

## Baselines
Max-accuracy member (default practice); random member; selective ensemble (Black et al. 2022); the full-data XGBoost; our talk's numbers (slides 12 and 13) as reference points.

## Current baseline (`src/run_baseline.py`)
Runs on COMPAS in about 30 seconds: samples 400 sparse models, keeps the Rashomon set (within 1 point of the best on validation), and compares picking a model by accuracy, by retraining stability, or at random. Prints test accuracy, retrain flip rate and pairwise disagreement.
```bash
python src/run_baseline.py --eps 0.01 --refits 10
```
**First run (2026-11-17, one train/validation/test split):**

| Selection rule | Size | Test acc | Retrain flip rate | Pairwise disagreement |
|---|---|---|---|---|
| By accuracy (default practice) | 12 | 0.684 | 0.204 | 0.075 |
| By stability | 6 | 0.680 | 0.060 | 0.023 |
| Random member (mean of 5) | 9.8 | 0.676 | 0.256 | 0.090 |

Set ambiguity on test: 0.243 (27 models), matching our talk. One split only, so treat this as a direction, not a result: week 1 is adding outer splits and confidence intervals.

**Optional: exact sparse trees with TreeFARMS.** `pip install treefarms` (tested with 0.2.4). The script then adds up to 500 enumerated trees (about 3,000 on COMPAS with the config in the code). They join the Rashomon set but are not yet used for stability selection, because a TreeFARMS tree has no spec to refit; defining that is an open design choice (see NOTES.md).

## Expected results and what would falsify them
We expect stability-selected models to cut retrain flips by roughly a third (from the 24-60% range in our retraining test) at equal accuracy, mostly on trees. If within-set stability is nearly constant (H1 false), the Rashomon set's arbitrariness is driven by data noise, not model choice, and selection cannot help: that is itself a publishable negative result (it supports Cooper et al.'s abstention view over Rudin et al.'s "pick from the set").

## Risks and limitations
- Sampling misses much of the true set (Marx et al. show this); TreeFARMS only covers trees. Report both.
- Stability measured by bootstrap is a proxy for real deployment drift.
- Selection on validation stability could overfit with few refits; use nested splits.
- COMPAS labels are rearrest, not crime; fairness numbers inherit that.

## 6-week plan
| Week | Work |
|---|---|
| 1 | Run baseline; add 10 outer splits and CIs; install TreeFARMS and check its API |
| 2 | TreeFARMS pool on COMPAS + FICO; stability score per tree |
| 3 | Recourse consistency for linear members; H3 |
| 4 | Adult, German; selective-ensemble baseline |
| 5 | Ablations: eps, R, stability metric; group-level flips |
| 6 | Write-up, figures, slides |

## Path to a workshop paper
Target: NeurIPS / ICML workshops on trustworthy ML or algorithmic fairness (e.g., AFME, XAI-in-action style venues; check the current year's calls). Story: "Rashomon sets give a free choice; spend it on stability." Needs H1-H2 on at least 3 datasets with CIs and the TreeFARMS pool.
