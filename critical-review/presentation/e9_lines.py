"""E9: chart-ready curves for the line graphs on slides 9, 10, 12 and 13.

L1 (slide 9): accuracy vs size, with each size's model picked on VALIDATION accuracy (E5's frontier picked on test,
   which flatters the simple models). Reported on test with a binomial standard error.
L2 (slide 10): gap to the best black box vs number of terms, along an L1 regularization path, 5-fold CV, three datasets.
L3 (slide 12): share of test defendants who flip vs the Rashomon tolerance eps (E1 recipe, eps 0 to 3 points).
L4 (slide 13): share flipped vs number of retrains, 1 to 30 (E6 recipe).
Same seeds and splits as E1/E4/E5/E6, so the published numbers must reappear (checked at the end).
"""
import json

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import RESULTS, binarize, load_compas
from e4_generality import load

out = {}
X, y, meta = load_compas()
B = binarize(X)
Xtr, Xte, ytr, yte, Btr, Bte = train_test_split(X, y, B, test_size=0.3, stratify=y, random_state=1)
Xtr, Xva, ytr, yva, Btr, Bva = train_test_split(Xtr, ytr, Btr, test_size=0.3, stratify=ytr, random_state=2)


def xgb(s=0):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=s)


# ---- candidates: E1/E5 recipe, verbatim ----
rng, cands = np.random.default_rng(0), []
for i in range(400):
    kind = rng.choice(["tree", "l1"])
    cols = list(rng.choice(B.columns, size=rng.integers(4, len(B.columns) + 1), replace=False))
    idx = rng.choice(len(ytr), size=len(ytr), replace=True)
    m = (DecisionTreeClassifier(max_depth=int(rng.integers(2, 5)), min_samples_leaf=int(rng.integers(20, 120)), random_state=i)
         if kind == "tree" else LogisticRegression(penalty="l1", C=float(rng.choice([0.01, 0.03, 0.1, 0.3])), solver="liblinear"))
    m.fit(Btr.iloc[idx][cols], ytr[idx])
    size = int(m.get_n_leaves()) if kind == "tree" else int((np.abs(m.coef_) > 1e-6).sum())
    pred = m.predict(Bte[cols])
    cands.append({"size": size, "val": float((m.predict(Bva[cols]) == yva).mean()), "test": float((pred == yte).mean()), "pred": pred})

# ---- L1: validation-picked frontier ----
n_te = len(yte)
by_size = {}
for c in cands:
    if c["size"] not in by_size or c["val"] > by_size[c["size"]]["val"]:
        by_size[c["size"]] = c
bb = {"gbm": GradientBoostingClassifier(random_state=0), "xgboost": xgb(), "logreg_full": LogisticRegression(max_iter=2000)}
bb_test = {k: float((m.fit(Xtr, ytr).predict(Xte) == yte).mean()) for k, m in bb.items()}
out["L1_frontier_val_picked"] = {
    "points": [{"size": s, "n_models": sum(c["size"] == s for c in cands), "test_acc": round(c["test"], 4),
                "se": round(float(np.sqrt(c["test"] * (1 - c["test"]) / n_te)), 4)} for s, c in sorted(by_size.items())],
    "black_box_test_acc": {k: round(v, 4) for k, v in bb_test.items()}, "test_people": n_te}

# ---- L3: flips vs eps ----
best = max(c["val"] for c in cands)
ref = max(cands, key=lambda c: c["val"])
L3 = []
for eps in np.round(np.arange(0, 0.0301, 0.0025), 4):
    S = np.array([c["pred"] for c in cands if c["val"] >= best - eps])
    L3.append({"eps_points": round(float(eps * 100), 2), "models_in_set": int(len(S)),
               "ambiguity": round(float((S != ref["pred"]).any(axis=0).mean()), 4)})
out["L3_flips_vs_eps"] = L3


# ---- L4: flips vs number of retrains (E6 recipe) ----
def curve(make, Ftr, Fte, n=30):
    P = []
    for s in range(n):
        idx = np.random.default_rng(100 + s).choice(len(ytr), size=len(ytr), replace=True)
        P.append(make(s).fit(Ftr.iloc[idx], ytr[idx]).predict(Fte))
    P = np.array(P)
    return [round(float((P[:k] != P[0]).any(axis=0).mean()), 4) for k in range(1, n + 1)]


out["L4_flips_vs_retrains"] = {
    "xgboost": curve(xgb, Xtr, Xte),
    "sparse_logreg_L1": curve(lambda s: LogisticRegression(penalty="l1", C=0.05, solver="liblinear"), Btr, Bte),
    "tree_depth3": curve(lambda s: DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=s), Btr, Bte),
}

# ---- L2: gap vs terms along the L1 path, 5-fold CV, best black box on the same folds ----
CS = [0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1]
datasets = {"compas": (X, B, y)}
for name in ("adult", "german"):
    datasets[name] = load(name)
out["L2_gap_vs_terms"] = {}
for name, (Xd, Bd, yd) in datasets.items():
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xd, yd))
    bbacc = {k: np.mean([(f().fit(Xd.iloc[tr], yd[tr]).predict(Xd.iloc[te]) == yd[te]).mean() for tr, te in folds])
             for k, f in {"gbm": lambda: GradientBoostingClassifier(random_state=0), "xgboost": xgb}.items()}
    top = max(bbacc.values())
    path = []
    for C in CS:
        accs, terms = [], []
        for tr, te in folds:
            m = LogisticRegression(penalty="l1", C=C, solver="liblinear").fit(Bd.iloc[tr], yd[tr])
            accs.append((m.predict(Bd.iloc[te]) == yd[te]).mean())
            terms.append((np.abs(m.coef_) > 1e-6).sum())
        path.append({"C": C, "terms": round(float(np.mean(terms)), 1), "cv_acc": round(float(np.mean(accs)), 4),
                     "gap_points": round(float((top - np.mean(accs)) * 100), 2)})
    out["L2_gap_vs_terms"][name] = {"best_black_box": max(bbacc, key=bbacc.get), "best_black_box_cv_acc": round(float(top), 4),
                                    "base_rate_majority": round(float(max(yd.mean(), 1 - yd.mean())), 4), "path": path}

# ---- checks against the published numbers ----
e1 = json.loads((RESULTS / "e1_rashomon.json").read_text())["rashomon"]["eps_0.01"]["ambiguity"]
e6 = json.loads((RESULTS / "e5_more.json").read_text())["e6_stability"]
out["checks"] = {
    "eps_1pt_matches_e1": abs(next(r for r in L3 if r["eps_points"] == 1.0)["ambiguity"] - e1) < 1e-3,
    "retrain_30_matches_e6": {k: abs(v[-1] - e6[k]["ambiguity"]) < 1e-3 for k, v in out["L4_flips_vs_retrains"].items()},
}
(RESULTS / "e9_lines.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
