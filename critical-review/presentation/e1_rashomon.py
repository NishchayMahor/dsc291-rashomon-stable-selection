"""E1: Rashomon break-test on COMPAS (takeaways 1 and 2).

Q1 (trade-off): how far are sparse/interpretable models from black boxes on held-out accuracy?
Q2 (multiplicity): among sparse models within eps of the best, how many people get conflicting predictions?
Metrics follow Marx, Calmon & Ustun (2020): ambiguity = share of test people whose prediction flips
for at least one model in the eps-Rashomon set; discrepancy = max share that differs from the reference model.
Pass/fail stated up front: Rudin's claim survives Q1 if the gap is within ~1-2 points; our takeaway 2 holds if
ambiguity is large (say >10%) even when every model in the set is "equally good".
"""
import json

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import RESULTS, binarize, corels_rule, load_compas

X, y, meta = load_compas()
B = binarize(X)
out = {"n": int(len(y)), "base_rate": float(y.mean())}

# ---- Q1: accuracy gap, 10-fold CV -------------------------------------------------
models = {
    "corels_fig3_rule_list": None,
    "sparse_logreg_L1": lambda: LogisticRegression(penalty="l1", C=0.05, solver="liblinear"),
    "tree_depth3": lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=50),
    "logreg_full": lambda: LogisticRegression(max_iter=2000),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=0),
    "gbm": lambda: GradientBoostingClassifier(random_state=0),
    "xgboost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=0),
}
cv = StratifiedKFold(10, shuffle=True, random_state=0)
acc = {k: [] for k in models}
acc["compas_decile_ge5"] = []
for tr, te in cv.split(X, y):
    for k, f in models.items():
        if f is None:
            pred = corels_rule(X.iloc[te])
        else:
            feats = B if k in ("sparse_logreg_L1", "tree_depth3") else X
            m = f().fit(feats.iloc[tr], y[tr])
            pred = m.predict(feats.iloc[te])
        acc[k].append(float((pred == y[te]).mean()))
    acc["compas_decile_ge5"].append(float(((meta.decile_score.values[te] >= 5).astype(int) == y[te]).mean()))
out["cv_accuracy"] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v))} for k, v in acc.items()}

# ---- Q2: Rashomon set of sparse models ---------------------------------------------
# 3-way split: the eps-Rashomon set is chosen on VALIDATION accuracy; flips are measured on a held-out TEST split
Xtr, Xte, ytr, yte, Btr, Bte = train_test_split(X, y, B, test_size=0.3, stratify=y, random_state=1)
Xtr, Xva, ytr, yva, Btr, Bva = train_test_split(Xtr, ytr, Btr, test_size=0.3, stratify=ytr, random_state=2)
cands = []
rng = np.random.default_rng(0)
for i in range(400):  # many sparse models: random feature subsets, depths, bootstraps
    kind = rng.choice(["tree", "l1"])
    cols = list(rng.choice(B.columns, size=rng.integers(4, len(B.columns) + 1), replace=False))
    idx = rng.choice(len(ytr), size=len(ytr), replace=True)
    if kind == "tree":
        m = DecisionTreeClassifier(max_depth=int(rng.integers(2, 5)), min_samples_leaf=int(rng.integers(20, 120)), random_state=i)
    else:
        m = LogisticRegression(penalty="l1", C=float(rng.choice([0.01, 0.03, 0.1, 0.3])), solver="liblinear")
    m.fit(Btr.iloc[idx][cols], ytr[idx])
    pred = m.predict(Bte[cols])
    vacc = float((m.predict(Bva[cols]) == yva).mean())
    n_terms = int(m.get_n_leaves()) if kind == "tree" else int((np.abs(m.coef_) > 1e-6).sum())
    cands.append({"kind": str(kind), "acc": vacc, "test_acc": float((pred == yte).mean()), "size": n_terms, "pred": pred})
best = max(c["acc"] for c in cands)
ref = max(cands, key=lambda c: c["acc"])
out["rashomon"] = {"selection": "validation accuracy", "best_sparse_val_acc": best, "ref_test_acc": ref["test_acc"]}
for eps in (0.005, 0.01, 0.02):
    S = [c for c in cands if c["acc"] >= best - eps]
    P = np.array([c["pred"] for c in S])
    flips = (P != ref["pred"]).any(axis=0)
    disc = max(float((p != ref["pred"]).mean()) for p in P)
    out["rashomon"][f"eps_{eps}"] = {
        "models_in_set": len(S),
        "ambiguity": float(flips.mean()),
        "discrepancy": disc,
        "people_flipped": int(flips.sum()),
        "test_people": int(len(yte)),
        "test_acc_range": [float(min(c["test_acc"] for c in S)), float(max(c["test_acc"] for c in S))],
        "size_range": [int(min(c["size"] for c in S)), int(max(c["size"] for c in S))],
    }
    if eps == 0.01:  # who flips: by race, for the fairness angle
        race = meta.race.values[Xte.index]
        out["rashomon"]["flip_rate_by_race_eps_0.01"] = {r: float(flips[race == r].mean()) for r in ["African-American", "Caucasian", "Hispanic"] if (race == r).sum() > 30}

(RESULTS / "e1_rashomon.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
