"""New experiments for the critical review (run after the Nov 19 presentation).

Reuses the presentation's data loaders, splits and candidate recipe (Presentation/experiments, read-only).
N1: optimal sparse risk scores (FasterRisk) vs the L1 path on census income and German credit:
    does a better search close the trade-off gap at readable sizes?
N2: stability-aware selection inside the COMPAS Rashomon set (eps = 1 point): pick by retrain stability
    (measured on validation data) instead of validation accuracy; compare test accuracy and stability.
N3: explanation stability: does XGBoost+SHAP's top reason for a defendant change across retrains, and
    how does that compare with the top reason of a sparse logistic model?
"""
import json
import sys
from pathlib import Path

import numpy as np

PRES = Path(__file__).resolve().parent.parent / "presentation"  # presentation loaders and splits
sys.path.insert(0, str(PRES))
OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)

from common import binarize, load_compas  # noqa: E402
from e4_generality import load  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

which = sys.argv[1:] or ["n1", "n2", "n3"]
res = json.loads((OUT / "new_experiments.json").read_text()) if (OUT / "new_experiments.json").exists() else {}


def xgb(s=0):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=s)


# ---------------- N1: FasterRisk vs L1 path ----------------
if "n1" in which:
    from fasterrisk.fasterrisk import RiskScoreClassifier, RiskScoreOptimizer

    X, y, _ = load_compas()
    data = {"compas": (X, binarize(X), y), "german": load("german"), "adult": load("adult")}
    n1 = {}
    for name, (Xd, Bd, yd) in data.items():
        folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xd, yd))
        bb = [[float((f().fit(Xd.iloc[tr], yd[tr]).predict(Xd.iloc[te]) == yd[te]).mean()) for tr, te in folds]
              for f in (lambda: GradientBoostingClassifier(random_state=0), xgb)]
        bbf = max(bb, key=np.mean)  # per-fold accuracy of the best black box, for paired fold-level gaps
        bbacc = float(np.mean(bbf))
        rows = []
        for k in (3, 5, 8, 10, 15, 20):
            accs = []
            for tr, te in folds:
                Btr = Bd.iloc[tr].values.astype(float)
                opt = RiskScoreOptimizer(X=Btr, y=np.where(yd[tr] == 1, 1, -1), k=k, lb=-5, ub=5, parent_size=10)
                opt.optimize()
                mult, b0, betas = opt.get_models()
                clf = RiskScoreClassifier(multiplier=mult[0], intercept=b0[0], coefficients=betas[0])
                pred = clf.predict(X=Bd.iloc[te].values.astype(float))
                accs.append(float(((pred == 1).astype(int) == yd[te]).mean()))
            rows.append({"k": k, "cv_acc": round(float(np.mean(accs)), 4), "cv_acc_sd": round(float(np.std(accs, ddof=1)), 4), "gap_points": round(float((bbacc - np.mean(accs)) * 100), 2), "gap_sd_points": round(float(np.std([(b - a) * 100 for a, b in zip(accs, bbf)], ddof=1)), 2)})
            print(name, rows[-1], flush=True)
        n1[name] = {"best_black_box_cv_acc": round(float(bbacc), 4), "best_black_box_cv_sd": round(float(np.std(bbf, ddof=1)), 4), "fasterrisk": rows}
    res["n1_fasterrisk"] = n1

# ---------------- shared COMPAS split + E1/E9 candidate recipe ----------------
if "n2" in which or "n3" in which:
    X, y, meta = load_compas()
    B = binarize(X)
    Xtr, Xte, ytr, yte, Btr, Bte = train_test_split(X, y, B, test_size=0.3, stratify=y, random_state=1)
    Xtr, Xva, ytr, yva, Btr, Bva = train_test_split(Xtr, ytr, Btr, test_size=0.3, stratify=ytr, random_state=2)

if "n2" in which:
    rng, cands = np.random.default_rng(0), []
    for i in range(400):  # verbatim E9 recipe, so the 27-model set is the one in the presentation
        kind = rng.choice(["tree", "l1"])
        cols = list(rng.choice(B.columns, size=rng.integers(4, len(B.columns) + 1), replace=False))
        idx = rng.choice(len(ytr), size=len(ytr), replace=True)
        if kind == "tree":
            hp = {"max_depth": int(rng.integers(2, 5)), "min_samples_leaf": int(rng.integers(20, 120))}
            make = (lambda hp=hp, i=i: DecisionTreeClassifier(random_state=i, **hp))
        else:
            hp = {"C": float(rng.choice([0.01, 0.03, 0.1, 0.3]))}
            make = (lambda hp=hp: LogisticRegression(penalty="l1", solver="liblinear", **hp))
        m = make().fit(Btr.iloc[idx][cols], ytr[idx])
        cands.append({"i": i, "kind": str(kind), "cols": cols, "make": make,
                      "val": float((m.predict(Bva[cols]) == yva).mean()),
                      "test": float((m.predict(Bte[cols]) == yte).mean()), "pred": m.predict(Bte[cols])})
    best = max(c["val"] for c in cands)
    S = [c for c in cands if c["val"] >= best - 0.01]

    def retrain_flip(c, F_eval, n=30):
        P = []
        for s in range(n):
            idx = np.random.default_rng(100 + s).choice(len(ytr), size=len(ytr), replace=True)
            P.append(c["make"]().fit(Btr.iloc[idx][c["cols"]], ytr[idx]).predict(F_eval[c["cols"]]))
        P = np.array(P)
        return float((P != P[0]).any(axis=0).mean())

    for c in S:
        c["val_flip"] = retrain_flip(c, Bva)  # selection signal: validation only
    acc_pick = max(S, key=lambda c: c["val"])
    stab_pick = min(S, key=lambda c: (c["val_flip"], -c["val"]))
    for c in (acc_pick, stab_pick):
        c["test_flip"] = retrain_flip(c, Bte)
    preds = np.array([c["pred"] for c in S])
    stable_half = sorted(S, key=lambda c: c["val_flip"])[: len(S) // 2]
    amb_all = float((preds != acc_pick["pred"]).any(axis=0).mean())
    amb_stable = float((np.array([c["pred"] for c in stable_half]) != stab_pick["pred"]).any(axis=0).mean())
    res["n2_stable_selection"] = {
        "set_size": len(S),
        "val_flip_range": [round(min(c["val_flip"] for c in S), 4), round(max(c["val_flip"] for c in S), 4)],
        "accuracy_pick": {"kind": acc_pick["kind"], "test_acc": round(acc_pick["test"], 4), "retrain_flip_test": round(acc_pick["test_flip"], 4)},
        "stability_pick": {"kind": stab_pick["kind"], "test_acc": round(stab_pick["test"], 4), "retrain_flip_test": round(stab_pick["test_flip"], 4)},
        "ambiguity_full_set": round(amb_all, 4),
        "ambiguity_most_stable_half": round(amb_stable, 4),
        "kinds_in_set": {k: sum(c["kind"] == k for c in S) for k in ("tree", "l1")},
    }
    print(json.dumps(res["n2_stable_selection"], indent=1), flush=True)

if "n3" in which:
    import shap

    feats = list(X.columns)
    tops_x, tops_l = [], []
    for s in range(30):
        idx = np.random.default_rng(100 + s).choice(len(ytr), size=len(ytr), replace=True)
        m = xgb(s).fit(Xtr.iloc[idx], ytr[idx])
        sv = shap.TreeExplainer(m).shap_values(Xte)
        tops_x.append(np.abs(sv).argmax(axis=1))
        l1 = LogisticRegression(penalty="l1", C=0.05, solver="liblinear").fit(Btr.iloc[idx], ytr[idx])
        contrib = Bte.values * l1.coef_[0]  # each term's contribution to this person's score
        tops_l.append(np.where(np.abs(contrib).max(axis=1) > 0, np.abs(contrib).argmax(axis=1), -1))
    TX, TL = np.array(tops_x), np.array(tops_l)

    def base(name):  # group related columns: age bands -> age, prior thresholds -> priors, juvenile counts -> juv
        return "juv" if name.startswith("juv") else name.split("_")[0]
    gx = np.vectorize(lambda k: base(feats[k]))(TX)
    bcols = list(Bte.columns)
    gl = np.vectorize(lambda k: "none" if k < 0 else base(bcols[k]))(TL)
    res["n3_grouped"] = {
        "xgb_shap_top_feature_changes": round(float((gx != gx[0]).any(axis=0).mean()), 4),
        "xgb_shap_pairwise_disagree": round(float(np.mean([(gx[a] != gx[b]).mean() for a in range(30) for b in range(a + 1, 30)])), 4),
        "sparse_l1_top_feature_changes": round(float((gl != gl[0]).any(axis=0).mean()), 4),
        "sparse_l1_pairwise_disagree": round(float(np.mean([(gl[a] != gl[b]).mean() for a in range(30) for b in range(a + 1, 30)])), 4),
    }
    print(json.dumps(res["n3_grouped"], indent=1), flush=True)
    res["n3_explanation_stability"] = {
        "retrains": 30,
        "xgb_shap_top_feature_changes": round(float((TX != TX[0]).any(axis=0).mean()), 4),
        "xgb_shap_top_feature_pairwise_disagree": round(float(np.mean([(TX[a] != TX[b]).mean() for a in range(30) for b in range(a + 1, 30)])), 4),
        "sparse_l1_top_term_changes": round(float((TL != TL[0]).any(axis=0).mean()), 4),
        "sparse_l1_top_term_pairwise_disagree": round(float(np.mean([(TL[a] != TL[b]).mean() for a in range(30) for b in range(a + 1, 30)])), 4),
        "xgb_top_feature_share_first_model": {feats[k]: round(float((TX[0] == k).mean()), 3) for k in np.unique(TX[0])},
    }
    print(json.dumps(res["n3_explanation_stability"], indent=1), flush=True)

(OUT / "new_experiments.json").write_text(json.dumps(res, indent=1))
print("saved", OUT / "new_experiments.json")
