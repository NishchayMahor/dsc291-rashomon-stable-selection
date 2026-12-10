"""E5-E8: experiments that close the gaps in 07-requirements-checklist.md (section E).

E5 Pareto frontier: accuracy vs model size for 400 sparse candidates + black boxes (COMPAS).
E6 Retraining stability: same model class, 30 seeds/bootstraps; flip rates for XGBoost vs sparse logistic vs tree.
    Separates "which equally good model" from plain training noise, and asks whether interpretable models are more stable.
E7 Tuned sparse models on Adult and German: CV-tuned L1 strength and tree depth. Does the gap to black boxes shrink?
E8 Per-person vote strip: 40 random test defendants x the 1-point Rashomon set (who flips), for a figure.
All outputs -> results/e5_more.json (chart-ready arrays).
"""
import json

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import RESULTS, binarize, corels_rule, load_compas

out = {}
X, y, meta = load_compas()
B = binarize(X)
Xtr, Xte, ytr, yte, Btr, Bte = train_test_split(X, y, B, test_size=0.3, stratify=y, random_state=1)
Xtr, Xva, ytr, yva, Btr, Bva = train_test_split(Xtr, ytr, Btr, test_size=0.3, stratify=ytr, random_state=2)

# ---- E5 + E8: candidates (same recipe as E1, validation-selected) ----
rng, cands = np.random.default_rng(0), []
for i in range(400):
    kind = rng.choice(["tree", "l1"])
    cols = list(rng.choice(B.columns, size=rng.integers(4, len(B.columns) + 1), replace=False))
    idx = rng.choice(len(ytr), size=len(ytr), replace=True)
    m = (DecisionTreeClassifier(max_depth=int(rng.integers(2, 5)), min_samples_leaf=int(rng.integers(20, 120)), random_state=i)
         if kind == "tree" else LogisticRegression(penalty="l1", C=float(rng.choice([0.01, 0.03, 0.1, 0.3])), solver="liblinear"))
    m.fit(Btr.iloc[idx][cols], ytr[idx])
    size = int(m.get_n_leaves()) if kind == "tree" else int((np.abs(m.coef_) > 1e-6).sum())
    cands.append({"kind": str(kind), "size": size, "val": float((m.predict(Bva[cols]) == yva).mean()),
                  "test": float((m.predict(Bte[cols]) == yte).mean()), "pred": m.predict(Bte[cols])})
bb = {}
for name, f, F in [("xgboost", lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=0), (Xtr, Xte)),
                   ("gbm", lambda: GradientBoostingClassifier(random_state=0), (Xtr, Xte)),
                   ("logreg_full", lambda: LogisticRegression(max_iter=2000), (Xtr, Xte))]:
    bb[name] = float((f().fit(F[0], ytr).predict(F[1]) == yte).mean())
bb["corels_fig3"] = float((corels_rule(Xte) == yte).mean())
bb["compas_decile_ge5"] = float(((meta.decile_score.values[Xte.index] >= 5).astype(int) == yte).mean())
out["e5_pareto"] = {"candidates": [{"kind": c["kind"], "size": c["size"], "test_acc": round(c["test"], 4)} for c in cands],
                    "reference_models_test_acc": bb}
# frontier: best test acc at each size
front = {}
for c in cands:
    front[c["size"]] = max(front.get(c["size"], 0), c["test"])
out["e5_pareto"]["frontier"] = {int(k): round(v, 4) for k, v in sorted(front.items())}

best = max(c["val"] for c in cands)
S = [c for c in cands if c["val"] >= best - 0.01]
P = np.array([c["pred"] for c in S])
pick = np.random.default_rng(7).choice(len(yte), size=40, replace=False)
out["e8_vote_strip"] = {"models": len(S), "people": [{"true": int(yte[j]), "votes": P[:, j].astype(int).tolist(),
                                                     "share_predict_rearrest": round(float(P[:, j].mean()), 3)} for j in pick]}
share = P.mean(axis=0)
out["e8_vote_strip"]["test_set_summary"] = {"unanimous": float(((share == 0) | (share == 1)).mean()),
                                           "contested_20_80": float(((share >= 0.2) & (share <= 0.8)).mean())}

# ---- E6: retraining stability across 30 seeds (bootstrap + seed), same hyperparameters ----
def stability(make, Ftr, Fte, n=30):
    preds, accs = [], []
    for s in range(n):
        idx = np.random.default_rng(100 + s).choice(len(ytr), size=len(ytr), replace=True)
        m = make(s).fit(Ftr.iloc[idx], ytr[idx])
        p = m.predict(Fte); preds.append(p); accs.append(float((p == yte).mean()))
    P = np.array(preds)
    return {"acc_mean": round(float(np.mean(accs)), 4), "acc_sd": round(float(np.std(accs)), 4),
            "ambiguity": round(float((P != P[0]).any(axis=0).mean()), 4),
            "mean_pairwise_disagreement": round(float(np.mean([(P[a] != P[b]).mean() for a in range(n) for b in range(a + 1, n)])), 4)}

out["e6_stability"] = {
    "xgboost": stability(lambda s: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=s), Xtr, Xte),
    "sparse_logreg_L1": stability(lambda s: LogisticRegression(penalty="l1", C=0.05, solver="liblinear"), Btr, Bte),
    "tree_depth3": stability(lambda s: DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=s), Btr, Bte),
}

# ---- E7: tuned sparse models on Adult and German (does Rudin's best reply hold?) ----
from e4_generality import load  # noqa: E402  (reuses the E4 loaders; e4 runs on import, fine)
out["e7_tuned"] = {}
for name in ("german", "adult"):
    Xd, Bd, yd = load(name)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    l1 = GridSearchCV(LogisticRegression(penalty="l1", solver="liblinear"), {"C": [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]}, cv=cv).fit(Bd, yd)
    tr = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [5, 20, 50]}, cv=cv).fit(Bd, yd)
    l1_terms = int((np.abs(l1.best_estimator_.coef_) > 1e-6).sum())
    out["e7_tuned"][name] = {"tuned_L1": {"cv_acc": round(float(l1.best_score_), 4), "C": l1.best_params_["C"], "terms": l1_terms},
                             "tuned_tree": {"cv_acc": round(float(tr.best_score_), 4), **tr.best_params_, "leaves": int(tr.best_estimator_.get_n_leaves())},
                             "note": "compare with e4 untuned sparse_logreg_L1"}
(RESULTS / "e5_more.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "e5_pareto"}, indent=1)[:4000])
