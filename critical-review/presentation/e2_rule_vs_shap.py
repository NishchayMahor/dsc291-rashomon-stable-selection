"""E2: side by side, rule list vs XGBoost + SHAP, for a few defendants (takeaway on faithfulness).

For each chosen person: the CORELS rule that fires (the model's real reason) next to the top SHAP features
for XGBoost. Also: how often SHAP ranks a feature the rule list ignores (juvenile counts, felony) in its top 2,
and how often the two models disagree at all. Also checks Rudin's ProPublica point: does adding race to a
surrogate fitted on COMPAS scores look "race-dependent" even though race is not an input we control?
"""
import json

import numpy as np
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from common import RESULTS, corels_rule, load_compas

X, y, meta = load_compas()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=0).fit(Xtr, ytr)
sv = shap.TreeExplainer(xgb).shap_values(Xte)
rule = corels_rule(Xte)
px = xgb.predict(Xte)
out = {"agree_rate": float((rule == px).mean())}

ignored = {"juv_fel", "juv_misd", "juv_other", "felony"}
top2 = np.argsort(-np.abs(sv), axis=1)[:, :2]
names = np.array(X.columns)
out["shap_top2_uses_feature_rule_ignores"] = float(np.mean([bool(set(names[t]) & ignored) for t in top2]))


def why_rule(r):
    if 18 <= r.age <= 20 and r.male == 1:
        return "age 18-20 and male"
    if 21 <= r.age <= 23 and 2 <= r.priors <= 3:
        return "age 21-23 and 2-3 priors"
    if r.priors > 3:
        return "more than 3 priors"
    return "no rule fired -> no arrest"


cases = []
pick = list(np.where(rule != px)[0][:2]) + list(np.where(rule == px)[0][:1])
for i in pick:
    r = Xte.iloc[i]
    order = np.argsort(-np.abs(sv[i]))[:3]
    cases.append({"person": {k: int(v) for k, v in r.items()}, "true": int(yte[i]),
                  "rule_pred": int(rule[i]), "rule_reason": why_rule(r),
                  "xgb_pred": int(px[i]), "shap_top3": [[names[j], round(float(sv[i][j]), 3)] for j in order]})
out["cases"] = cases

# ProPublica-style surrogate: regress COMPAS high/low score on features WITH race; see if race "matters"
hi = (meta.decile_score.values >= 5).astype(int)
Xr = X.copy()
Xr["black"] = (meta.race.values == "African-American").astype(int)
s1 = LogisticRegression(max_iter=2000).fit(Xr, hi)
s0 = LogisticRegression(max_iter=2000).fit(X, hi)
out["surrogate"] = {"coef_black_with_age_priors_controls": float(s1.coef_[0][-1]),
                    "acc_with_race": float(s1.score(Xr, hi)), "acc_without_race": float(s0.score(X, hi)),
                    "note": "a nonzero race coefficient in a surrogate does not show COMPAS uses race; it can come from features COMPAS uses that we do not have (Rudin's point)"}
(RESULTS / "e2_rule_vs_shap.json").write_text(json.dumps(out, indent=2, default=str))
print(json.dumps(out, indent=2, default=str))
