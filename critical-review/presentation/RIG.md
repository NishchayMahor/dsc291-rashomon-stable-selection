# Rig

**One-liner:** Apple M4 MacBook (24 GB, macOS 15.5), Python 3.12 in a throwaway uv env (scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, pandas 3.1.1); CPU only, all seeds fixed; COMPAS (ProPublica two-year, n = 6,172), UCI Adult (n = 32,561), UCI German credit (n = 1,000); each run takes a few minutes.

| Exp | Question | Data / split | Models | Metric |
|---|---|---|---|---|
| E1 | Trade-off size; multiplicity in the 1-pt Rashomon set | COMPAS; 10-fold CV; then 49/21/30 train/val/test | rule list, L1 logistic, CART d3, logistic, RF, GBM, XGBoost; 400 sparse candidates | accuracy; ambiguity, discrepancy (Marx et al. 2020) |
| E2 | Rule list vs XGBoost + TreeSHAP | COMPAS 70/30 | rule list, XGBoost | agreement, SHAP top-2 overlap, cases |
| E3 | Simulatability vs accuracy | COMPAS 70/30 | dense logistic (120 features), L1, CART d3, rule list | accuracy, hand steps |
| E4 | Generality | Adult, German; 5-fold CV + 49/21/30 | L1, CART d3, logistic, GBM, XGBoost; 300 sparse candidates | accuracy gap, ambiguity |
| E5 | Trade-off curve | COMPAS 49/21/30 | 400 sparse candidates + black boxes | test accuracy by model size |
| E6 | Retraining stability | COMPAS 49/21/30; 30 bootstraps/seeds | XGBoost, L1, CART d3 (fixed hyperparameters) | ambiguity, mean pairwise disagreement |
| E7 | Does tuning close the gap? | Adult, German; 5-fold CV grid search | tuned L1, tuned CART | CV accuracy, model size |
| E8 | Who flips | COMPAS test, 1-pt set (27 models) | — | per-person vote share |

Reproduce: `sh experiments/run_all.sh` (all) or `uv run --with scikit-learn --with pandas --with xgboost python e5_more.py`.
