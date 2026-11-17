"""P1 baseline: pick a model from the Rashomon set by retraining stability instead of by accuracy.

1. Sample ~400 sparse candidates (L1 logistic / shallow CART on random feature subsets), as in our talk (slide 12).
   If `treefarms` is installed, its enumerated trees are added as a second candidate pool.
2. eps-Rashomon set = candidates within eps of the best VALIDATION accuracy.
3. For each member, refit its exact spec on R bootstraps of train; instability = mean disagreement
   between refits and the original on the VALIDATION split (no test data used for selection).
4. Compare selection rules on the held-out TEST split:
   - by_accuracy: max validation accuracy (the default practice)
   - by_stability: min validation instability, among set members
   - random: a uniformly random set member (averaged)
   Reported: test accuracy, test retrain flip rate (fresh bootstraps, new seeds), test pairwise disagreement.

Usage: python src/run_baseline.py [--eps 0.01] [--n-cands 400] [--refits 10]
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from common import binarize, load_compas, pairwise_disagreement, splits

ap = argparse.ArgumentParser()
ap.add_argument("--eps", type=float, default=0.01)
ap.add_argument("--n-cands", type=int, default=400)
ap.add_argument("--refits", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

X, y, meta = load_compas()
B = binarize(X)
_, (ytr, yva, yte), (Btr, Bva, Bte) = splits(X, y, B)
rng = np.random.default_rng(args.seed)


def size_of(m):
    return int(m.get_n_leaves()) if isinstance(m, DecisionTreeClassifier) else int((np.abs(m.coef_) > 1e-6).sum())


# ---- 1. candidate pool (sampling) ---------------------------------------------------
cands = []
for i in range(args.n_cands):
    kind = rng.choice(["tree", "l1"])
    cols = list(rng.choice(B.columns, size=int(rng.integers(4, len(B.columns) + 1)), replace=False))
    idx = rng.choice(len(ytr), size=len(ytr), replace=True)
    if kind == "tree":
        m = DecisionTreeClassifier(max_depth=int(rng.integers(2, 5)), min_samples_leaf=int(rng.integers(20, 120)), random_state=i)
    else:
        m = LogisticRegression(penalty="l1", C=float(rng.choice([0.01, 0.03, 0.1, 0.3])), solver="liblinear")
    m.fit(Btr.iloc[idx][cols], ytr[idx])
    cands.append({"src": "sample", "kind": str(kind), "spec": clone(m), "cols": cols, "model": m,
                  "val_acc": float((m.predict(Bva[cols]) == yva).mean()), "size": size_of(m)})

# ---- 1b. optional TreeFARMS pool ----------------------------------------------------
try:
    from treefarms import TREEFARMS  # noqa: F401
    HAVE_TF = True
except ImportError:
    HAVE_TF = False
    print("[optional] treefarms not installed: using sampled candidates only (pip install treefarms).")
if HAVE_TF:
    # Tested with treefarms 0.2.4. It needs a 0-based index and a *named* label Series; with regularization
    # 0.01 it returns one trivial tree on COMPAS, 0.0005 / 0.05 gives ~3,000 trees. Its bound is on the
    # training objective, so trees are filtered by validation accuracy below like every other candidate.
    try:
        import contextlib
        import io
        cfg = {"regularization": 0.0005, "rashomon_bound_multiplier": 0.05, "depth_budget": 4}
        with contextlib.redirect_stdout(io.StringIO()):  # treefarms prints its full config and progress
            tf = TREEFARMS(cfg)
            tf.fit(Btr.reset_index(drop=True).astype(int), pd.Series(ytr, name="y"))
        n_all = int(tf.get_tree_count())
        n_tf = min(n_all, 500)
        Bva0 = Bva.reset_index(drop=True).astype(int)
        for t in range(n_tf):
            tree = tf[t]
            cands.append({"src": "treefarms", "kind": "tree", "spec": None, "cols": list(B.columns), "model": tree,
                          "val_acc": float((np.asarray(tree.predict(Bva0)).ravel() == yva).mean()), "size": -1})
        print(f"[treefarms] enumerated {n_all} trees, added the first {n_tf}")
    except Exception as e:  # keep the baseline runnable if the API differs
        print(f"[treefarms] failed ({e!r}); continuing with sampled candidates")

# ---- 2. Rashomon set ----------------------------------------------------------------
best = max(c["val_acc"] for c in cands)
S = [c for c in cands if c["val_acc"] >= best - args.eps]
print(f"Rashomon set (eps={args.eps}): {len(S)} of {len(cands)} candidates, best val acc {best:.3f}")


# ---- 3. retraining instability on validation ----------------------------------------
def refit_preds(c, Bev, seeds):
    """Refit candidate c's spec on bootstraps of train; return refit predictions on Bev."""
    out = []
    for s in seeds:
        r = np.random.default_rng(s)
        idx = r.choice(len(ytr), size=len(ytr), replace=True)
        m = clone(c["spec"])
        if hasattr(m, "random_state"):
            m.set_params(random_state=int(s))
        m.fit(Btr.iloc[idx][c["cols"]], ytr[idx])
        out.append(m.predict(Bev[c["cols"]]))
    return np.array(out)


S_sel = [c for c in S if c["spec"] is not None]  # TreeFARMS trees have no refit spec in this baseline
for c in S_sel:
    P = refit_preds(c, Bva, seeds=range(1000, 1000 + args.refits))
    c["val_instab"] = float((P != c["model"].predict(Bva[c["cols"]])).mean())


# ---- 4. compare selection rules on test ---------------------------------------------
def evaluate(c):
    base = c["model"].predict(Bte[c["cols"]])
    P = refit_preds(c, Bte, seeds=range(5000, 5000 + args.refits))  # fresh seeds, not the selection seeds
    allp = np.vstack([base[None, :], P])
    return {"test_acc": float((base == yte).mean()),
            "retrain_flip_rate": float((allp != base).any(axis=0).mean()),  # share of people who flip at least once
            "retrain_pairwise_dis": pairwise_disagreement(allp),
            "val_acc": c["val_acc"], "size": c["size"], "kind": c["kind"]}


rows = {"by_accuracy": evaluate(max(S_sel, key=lambda c: c["val_acc"])),
        "by_stability": evaluate(min(S_sel, key=lambda c: c["val_instab"]))}
rand = [evaluate(S_sel[i]) for i in rng.choice(len(S_sel), size=min(5, len(S_sel)), replace=False)]
rows["random_member(mean of 5)"] = {k: (float(np.mean([r[k] for r in rand])) if k != "kind" else "-") for k in rand[0]}

# set-level arbitrariness on test, for context (Marx et al. 2020 ambiguity)
Pset = np.array([c["model"].predict(Bte[c["cols"]]) for c in S_sel])
ref = max(S_sel, key=lambda c: c["val_acc"])["model"].predict(Bte[max(S_sel, key=lambda c: c["val_acc"])["cols"]])
amb = float((Pset != ref).any(axis=0).mean())

table = pd.DataFrame(rows).T[["kind", "size", "val_acc", "test_acc", "retrain_flip_rate", "retrain_pairwise_dis"]]
pd.set_option("display.float_format", "{:.3f}".format)
print("\nSelection rule comparison (COMPAS, held-out test):")
print(table.to_string())
print(f"\nTest ambiguity across the eps-set: {amb:.3f}  (our talk, slide 12, at eps=0.01: 0.243)")
print("H2 (README) points the right way on this split if by_stability has a lower retrain_flip_rate at test_acc within eps of by_accuracy.")
