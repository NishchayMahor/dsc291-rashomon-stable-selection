# Open design choices (P1)
- **Stability metric.** Bootstrap-refit disagreement on validation (current). Alternatives: seed-only refits, Rashomon capacity (Hsu & Calmon), disagreement under a time-shifted split. Pick one primary metric before looking at test results.
- **Candidate pool.** Sampling (the recipe from our talk) underestimates the set (Marx et al. 2020). TreeFARMS gives exact trees, but the API in `run_baseline.py` (`TREEFARMS(config)`, `get_tree_count()`, `tf[i].predict`) is verified against treefarms 0.2.4 and runs; TreeFARMS trees also have no "spec" to refit, so stability for them needs a definition (e.g. re-enumerate on bootstraps and match trees by structure).
- **eps.** 1 point on validation, matching our talk; sweep 0.5/1/2.
- **Recourse consistency (H3)** is not in the baseline yet; needs actionable-feature definitions for COMPAS (age and priors are not actionable, which may make recourse moot there; FICO is better for H3).
- **Selection leakage.** Selection uses validation only; test uses fresh refit seeds. Keep it that way.
- **FICO access** needs registration on the FICO site; use an OpenML mirror instead (see "OpenML HELOC IDs" below; 45023 is HELOC but a transformed version).

## Verification status
- Every related-work entry was checked to exist (title + authors) via the arXiv API or Crossref on 2026-11-10. **Venues and years were verified on 2026-11-17** (see below); README.md and references.bib now carry them.
- Code **ran end to end on 2026-11-17** (`pip install -r requirements.txt`, Python 3.12), with and without `treefarms` 0.2.4. TreeFARMS needed a 0-based index, a named label Series and a smaller regularization (0.0005) to return more than one trivial tree; the code now does this.

## Resolved unknowns (checked 2026-11-17)

### Venues: VERIFIED
Sources: arXiv `journal_ref`/`comment` fields (export.arxiv.org API), PMLR and JMLR paper pages, OpenReview API, Crossref DOI records. DBLP was not usable (bot challenge), so it was not used.

| Ref | Venue, year | Source |
|---|---|---|
| Lipton | ICML WHI workshop 2016; ACM Queue 2018 and CACM 2018 | arXiv comment; Crossref (10.1145/3236386.3241340, 10.1145/3233231) |
| Rudin | Nature Machine Intelligence 1:206-215, 2019 | arXiv journal_ref |
| Marx, Calmon, Ustun | ICML 2020 (PMLR v119) | proceedings.mlr.press/v119/marx20a.html |
| Semenova, Rudin, Parr | FAccT 2022 | arXiv journal_ref + DOI 10.1145/3531146.3533232 |
| Xin et al. (TreeFARMS) | NeurIPS 2022 (oral) | arXiv comment; TreeFARMS README |
| Black, Raghavan, Barocas | FAccT 2022 | Crossref DOI 10.1145/3531146.3533149 |
| Black, Leino, Fredrikson | ICLR 2022 (poster) | OpenReview HfUyCRBeQc |
| Rudin et al. 2024 | ICML 2024 (spotlight) | arXiv journal_ref |
| Hsu, Calmon | NeurIPS 2022 | arXiv comment; Crossref 10.52202/068431-2101 |
| Watson-Daniels, Parkes, Ustun | AAAI 2023 | Crossref 10.1609/aaai.v37i9.26227 |
| Pawelczyk et al. | UAI 2020 (PMLR v124) | arXiv journal_ref |
| Ustun, Spangher, Liu | FAT* 2019 | arXiv comment; DOI 10.1145/3287560.3287566 |
| D'Amour et al. | **JMLR 23, 2022** (README had only "2020") | jmlr.org/papers/v23/20-1335.html |
| Cooper et al. | AAAI 2024 | arXiv comment; Crossref 10.1609/aaai.v38i20.30203 |

No venue in the README was wrong. Two were incomplete and are now fixed: D'Amour (published JMLR 2022) and Lipton (workshop + 2018 journal versions).

### TreeFARMS Python API: VERIFIED from source, and RUN 2026-11-17 (see Verification status)
Checked the GitHub repo https://github.com/ubc-systopia/treeFarms (README, `treefarms/example.py`, `treefarms/model/treefarms.py`, `treefarms/model/tree_classifier.py`) and PyPI.
- PyPI package name: `treefarms` (latest 0.2.4; releases 0.1.0, 0.2.1, 0.2.3, 0.2.4; requires Python >= 3.7). Install: `pip install treefarms` (README also lists `attrs packaging editables pandas scikit-learn sortedcontainers gmpy2 matplotlib`; the module imports `timbertrek`).
- Constructor: `from treefarms import TREEFARMS; model = TREEFARMS(config)` where `config` is a dict.
- Key config keys: `regularization` (penalty per leaf, default 0.05; README recommends > 1/n and above 0.02 for speed), `rashomon_bound_multiplier` (bound = (1 + m) * optimal objective, default 0.05; set size grows exponentially in it), alternatives `rashomon_bound` or `rashomon_bound_adder` (mutually exclusive with the multiplier), `depth_budget` (root alone counts as depth 1; 0 = unlimited), `time_limit`, `worker_limit`, `verbose`.
- Fit: `model.fit(X, y)` with `X` a pandas DataFrame and `y` a pandas Series (it reads `y.name`). The example uses pre-binarized COMPAS (`binned.csv`), so plan to binarize features first.
- Count trees: `model.get_tree_count()`.
- Tree i: `model[i]` returns a `TreeClassifier`; then `model[i].predict(X)` (X must be a DataFrame; it uses `X.values`), `.score(X, y)`, `.leaves()`, `.nodes()`, `.features()`.
- `TREEFARMS.predict` itself raises `NotImplementedError`, so always predict through `model[i]`.
- Conclusion: the calls in `src/run_baseline.py` (`TREEFARMS(cfg)`, `fit(Btr, pd.Series(ytr))`, `get_tree_count()`, `tf[t].predict(Bva)`) match the source. Not executed here; the "size" of a tree could use `.leaves()` instead of -1.
- Objective is misclassification + regularization * leaves on training data, not validation accuracy. The eps in TreeFARMS is a multiplicative bound on that objective, so it is not the same as our "1 accuracy point on validation". Filter TreeFARMS trees on validation accuracy afterwards.

### OpenML HELOC IDs: VERIFIED (via OpenML API)
- **45023** "heloc" v1: is HELOC, but the tabular-benchmark version (github.com/LeoGrin/tabular-benchmark): 10,000 rows, 5,000 per class, 23 columns incl. target. Transformed and balanced, so not the original data.
- 45026 "heloc" v2: same description as 45023.
- **45554** "FICO-HELOC-cleaned" v2: 9,871 rows (5,136 / 4,735), 24 columns incl. target, has missing values; description says sourced from Kaggle with rows that were all `-9` removed.
- **46932** "heloc" v3 (TabArena): 10,459 rows (5,459 / 5,000), 24 columns, no missing values. 10,459 is the size usually cited for the original FICO file (not checked against FICO itself).
- Recommendation: use 46932 (closest to original) or 45554 (cleaned); report which. Target column is `RiskPerformance` in all.

### Still unverified
- FICO community page (community.fico.com) returned HTTP 403 to automated fetches; the link is from the README and was not re-checked.
- The RID code link given in the Donnelly et al. abstract (github.com/jdonnelly36/RashomonImportanceDistribution) returned 404 on 2026-11-17.
- Venue of Watson-Daniels et al., "Predictive Churn with the Set of Good Models" (arXiv 2402.07745): only arXiv/CoRR found.
- No public code found for selective ensembles (Black et al. 2022).
