"""Shared COMPAS loading, following ProPublica's filtering (compas-analysis notebook)."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data" / "compas-scores-two-years.csv"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


def load_compas():
    df = pd.read_csv(DATA)
    # ProPublica's filters: screening within 30 days of arrest, valid recid flag, not ordinary traffic, has charge degree
    df = df[(df.days_b_screening_arrest <= 30) & (df.days_b_screening_arrest >= -30)
            & (df.is_recid != -1) & (df.c_charge_degree != "O") & (df.score_text != "N/A")].copy()
    X = pd.DataFrame({
        "age": df.age,
        "priors": df.priors_count,
        "juv_fel": df.juv_fel_count,
        "juv_misd": df.juv_misd_count,
        "juv_other": df.juv_other_count,
        "male": (df.sex == "Male").astype(int),
        "felony": (df.c_charge_degree == "F").astype(int),
    })
    y = df.two_year_recid.values
    meta = df[["race", "decile_score", "sex", "age"]].reset_index(drop=True)
    return X.reset_index(drop=True), y, meta


def corels_rule(X):
    """Rudin Fig. 3 rule list, verbatim: 18-20 & male, or 21-23 & 2-3 priors, or >3 priors -> arrest."""
    a, p, m = X.age.values, X.priors.values, X.male.values
    return (((a >= 18) & (a <= 20) & (m == 1)) | ((a >= 21) & (a <= 23) & (p >= 2) & (p <= 3)) | (p > 3)).astype(int)


def binarize(X):
    """Threshold features so sparse models stay readable (age bands, prior counts)."""
    B = pd.DataFrame(index=X.index)
    for lo, hi in [(18, 20), (21, 23), (24, 25), (26, 30), (31, 40), (41, 200)]:
        B[f"age_{lo}_{hi}"] = ((X.age >= lo) & (X.age <= hi)).astype(int)
    for t in [0, 1, 2, 3, 5, 10]:
        B[f"priors_gt_{t}"] = (X.priors > t).astype(int)
    B["juv_any"] = ((X.juv_fel + X.juv_misd + X.juv_other) > 0).astype(int)
    B["male"] = X.male
    B["felony"] = X.felony
    return B


def seeds(n):
    return np.arange(n)
