# Experiments, one line each

- **E1, Rashomon break-test:** compare simple and black-box models on COMPAS, then collect the simple models within 1 point of the best and count how many defendants get different predictions depending on which one you pick.
- **E2, real reason vs explanation:** put Rudin's 3-rule model next to XGBoost with SHAP attributions for the same defendants, and count where the two disagree.
- **E3, can a person follow it?:** count the hand-calculation steps each model needs for one prediction (dense linear, sparse linear, small tree, rule list) against its accuracy.
- **E4, beyond COMPAS:** repeat E1 on census income (Adult) and German credit to see if the small gap and the disagreement hold on other data.
- **E5, the trade-off curve:** plot accuracy against model size for 400 simple models and the black boxes, to see where accuracy stops improving.
- **E6, retraining stability:** retrain the same model 30 times on resampled data and count how many people's predictions change, for XGBoost, sparse logistic and a small tree.
- **E7, does better search close the gap?:** tune the simple models on Adult and German credit and check whether they catch the black boxes, and how big they get doing it.
- **E8, who flips:** for 40 real defendants, show how each of the 27 equally good models votes, to make the disagreement visible.
