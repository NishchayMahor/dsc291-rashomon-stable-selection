"""E3: Lipton §4.1 made inspectable (takeaway 3: linear vs sparse is a size question).

Fit (a) a dense logistic model on many one-hot / interaction features, (b) an L1-sparse logistic model,
(c) a depth-3 tree, (d) the CORELS rule list. For each report test accuracy and a simulatability cost:
the number of arithmetic/compare steps a person needs to reproduce one prediction by hand.
Pass for Lipton: the dense linear model costs far more steps than the tree at similar accuracy.
Pass for Rudin: the sparse linear model and rule list are cheap AND about as accurate.
"""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeClassifier

from common import RESULTS, binarize, corels_rule, load_compas

X, y, _ = load_compas()
B = binarize(X)
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
D = pd.DataFrame(poly.fit_transform(B), columns=poly.get_feature_names_out(B.columns))
idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=1)

rows = []
dense = LogisticRegression(max_iter=5000, C=1.0).fit(D.iloc[idx_tr], y[idx_tr])
nz = int((np.abs(dense.coef_) > 1e-6).sum())
rows.append({"model": f"dense logistic, {D.shape[1]} engineered features", "acc": dense.score(D.iloc[idx_te], y[idx_te]), "terms": nz, "hand_steps": 2 * nz})
sp = LogisticRegression(penalty="l1", C=0.02, solver="liblinear").fit(B.iloc[idx_tr], y[idx_tr])
nz = int((np.abs(sp.coef_) > 1e-6).sum())
rows.append({"model": "sparse logistic (L1)", "acc": sp.score(B.iloc[idx_te], y[idx_te]), "terms": nz, "hand_steps": 2 * nz})
t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50).fit(B.iloc[idx_tr], y[idx_tr])
rows.append({"model": "decision tree, depth 3", "acc": t.score(B.iloc[idx_te], y[idx_te]), "terms": int(t.get_n_leaves()), "hand_steps": 3})
r = corels_rule(X.iloc[idx_te])
rows.append({"model": "CORELS rule list (Rudin Fig. 3)", "acc": float((r == y[idx_te]).mean()), "terms": 3, "hand_steps": 3})
for row in rows:
    row["acc"] = round(float(row["acc"]), 4)
(RESULTS / "e3_simulatability.json").write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
