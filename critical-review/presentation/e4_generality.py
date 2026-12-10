"""E4: does E1's pattern (small trade-off, large multiplicity) hold beyond COMPAS?

Datasets (UCI, open): German credit (1,000 loans, good/bad) and Adult (32.6k people, income > 50K).
Same recipe as E1: 5-fold CV accuracy for sparse vs black-box models; then a validation-chosen
1-point Rashomon set of sparse models and test-set ambiguity/discrepancy.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from common import HERE, RESULTS


def load(name):
    if name == "german":
        df = pd.read_csv(HERE / "data/german.data", sep=" ", header=None)
        y = (df[20] == 1).astype(int).values  # 1 = good credit
        df = df.drop(columns=[20])
    else:
        cols = ["age", "workclass", "fnlwgt", "education", "edu_num", "marital", "occupation", "relationship", "race", "sex", "cap_gain", "cap_loss", "hours", "country", "income"]
        df = pd.read_csv(HERE / "data/adult.data", header=None, names=cols, skipinitialspace=True)
        y = (df.income == ">50K").astype(int).values
        df = df.drop(columns=["income", "fnlwgt"])
    num = df.select_dtypes("number").columns
    X = pd.get_dummies(df, drop_first=False).astype(float)
    # binarized view for sparse models: quartile thresholds on numeric columns + the one-hots
    B = X.drop(columns=num).copy()
    for c in num:
        for q in (0.25, 0.5, 0.75):
            t = df[c].quantile(q)
            B[f"{c}_gt_{t:g}"] = (df[c] > t).astype(float)
    B = B.loc[:, B.std() > 0]
    X.columns, B.columns = X.columns.astype(str), B.columns.astype(str)  # German has integer column names
    return X, B, y


def main():
    res = {}
    for name in ("german", "adult"):
        X, B, y = load(name)
        r = {"n": int(len(y)), "base_rate": float(y.mean())}
        models = {
            "sparse_logreg_L1": (lambda: LogisticRegression(penalty="l1", C=0.05, solver="liblinear"), B),
            "tree_depth3": (lambda: DecisionTreeClassifier(max_depth=3, min_samples_leaf=20), B),
            "logreg_full": (lambda: LogisticRegression(max_iter=3000), X),
            "gbm": (lambda: GradientBoostingClassifier(random_state=0), X),
            "xgboost": (lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=0), X),
        }
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        acc = {k: [] for k in models}
        for tr, te in cv.split(X, y):
            for k, (f, F) in models.items():
                acc[k].append(float((f().fit(F.iloc[tr], y[tr]).predict(F.iloc[te]) == y[te]).mean()))
        r["cv_accuracy"] = {k: round(float(np.mean(v)), 4) for k, v in acc.items()}

        Btr, Bte, ytr, yte = train_test_split(B, y, test_size=0.3, stratify=y, random_state=1)
        Btr, Bva, ytr, yva = train_test_split(Btr, ytr, test_size=0.3, stratify=ytr, random_state=2)
        rng, cands = np.random.default_rng(0), []
        for i in range(300):
            cols = list(rng.choice(B.columns, size=int(rng.integers(max(4, B.shape[1] // 3), B.shape[1] + 1)), replace=False))
            idx = rng.choice(len(ytr), size=len(ytr), replace=True)
            m = (DecisionTreeClassifier(max_depth=int(rng.integers(2, 5)), min_samples_leaf=int(rng.integers(10, 80)), random_state=i)
                 if rng.random() < 0.5 else LogisticRegression(penalty="l1", C=float(rng.choice([0.01, 0.03, 0.1])), solver="liblinear"))
            m.fit(Btr.iloc[idx][cols], ytr[idx])
            cands.append({"val": float((m.predict(Bva[cols]) == yva).mean()), "pred": m.predict(Bte[cols])})
        best = max(c["val"] for c in cands)
        ref = max(cands, key=lambda c: c["val"])
        S = np.array([c["pred"] for c in cands if c["val"] >= best - 0.01])
        r["rashomon_eps_0.01"] = {"models_in_set": int(len(S)), "ambiguity": float((S != ref["pred"]).any(axis=0).mean()),
                                  "discrepancy": float(max((p != ref["pred"]).mean() for p in S)), "test_people": int(len(yte))}
        res[name] = r
    (RESULTS / "e4_generality.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
