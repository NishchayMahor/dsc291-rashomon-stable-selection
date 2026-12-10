# Critical review of Rudin (2019): experiment code

Code behind the experiments in my DSC 291 (Fall 2026, UCSD) critical review of Rudin, "Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead" (*Nature Machine Intelligence*, 2019).

- `presentation/`: the experiments shown in our Nov 19 class presentation of Lipton (2018) and Rudin (2019). `EXPERIMENTS.md` describes each one in a line, and `RIG.md` lists the setup and splits. Results are in `presentation/results/*.json`.
- `followups/new_experiments.py`: the three follow-up experiments run after the presentation, reusing the presentation's loaders, splits and candidate models.
  - N1 (review Table 1): FasterRisk sparse risk scores with 3 to 20 terms against the best black box, 5-fold cross-validation, on COMPAS, German credit and census income.
  - N2 (Follow-up B): within the 27-model COMPAS Rashomon set, pick a model by retraining stability on validation data instead of by validation accuracy.
  - N3 (Follow-up C): across 30 bootstrap retrains, how often each defendant's top reason changes, for XGBoost with SHAP and for a sparse logistic model.
  Results are in `followups/results/new_experiments.json`.

## Data

The datasets are public and not stored here. Download them into `presentation/data/`:

- COMPAS: `compas-scores-two-years.csv` from https://github.com/propublica/compas-analysis
- Census income: `adult.data` from https://archive.ics.uci.edu/dataset/2/adult
- German credit: `german.data` from https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

## Run

```sh
cd presentation && sh run_all.sh          # E1 to E5 (then python e9_lines.py)
cd ../followups && python new_experiments.py n1 n2 n3
```

Needs scikit-learn, pandas, xgboost and shap. N1 also needs `fasterrisk` (install with `pip install fasterrisk --no-deps`; under NumPy 2, change `.tostring()` to `.tobytes()` in `fasterrisk/rounding.py`). Seeds are fixed throughout.
