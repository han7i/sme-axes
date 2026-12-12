# -*- coding: utf-8 -*-
"""Design matrix, L2 logistic, Platt calibration and prevalence alignment.

This is the maths behind the S/E/M scores, kept dependency-light (numpy).

Design (86 columns) = 44 net-positive tag confidences + 30 tag indicators
+ 2 duration columns + 10 numeric/release columns.  See docs/SME_CALC.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY_F = [
    "f_nukige", "f_highsex", "f_lowsex", "f_nosex", "f_sexual_content",
    "f_drama", "f_nakige", "f_utsuge", "f_mystery", "f_scifi", "f_thriller",
    "f_fantasy", "f_horror", "f_romance", "f_comedy", "f_highschool", "f_slice",
    "f_harem", "f_singleheroine", "f_manyheroines", "f_longcommon", "f_dating",
    "f_otome", "f_multiend", "f_linear", "f_branching", "f_noromance",
    "f_action", "f_kinetic", "f_episodic",
]

NUM_COLS = [
    "has18", "has_non18", "all_ages", "rel_unknown", "has_console",
    "sexual_share", "n_chars", "n_female_main", "n_tags_pos", "first_release_year",
]

N_FOLDS, N_SEEDS = 5, 3

ERAS = ["<=1994", "1995-99", "2000-04", "2005-09", "2010-14", "2015-19", ">=2020"]


def era_of(year) -> str:
    if pd.isna(year):
        return "NA"
    for hi, name in [(1994, "<=1994"), (1999, "1995-99"), (2004, "2000-04"),
                     (2009, "2005-09"), (2014, "2010-14"), (2019, "2015-19")]:
        if year <= hi:
            return name
    return ">=2020"


# --------------------------------------------------------------------------- #
# numerics
# --------------------------------------------------------------------------- #
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def fit_ridge(Xa, ya, alpha, iters=60, sw=None):
    """L2-penalised logistic by Newton/IRLS; intercept unpenalised.

    The data term is divided by n so that `alpha` means the same thing as in
    statsmodels' ``GLM.fit_regularized`` (``-loglike/n + alpha*penalty``).

    ``sw`` (optional) are per-row sample weights, used by the v3 variants to
    put two label sources on an equal total footing.  ``sw=None`` is exactly
    the unweighted fit bit-for-bit.
    """
    A = np.column_stack([np.ones(len(Xa)), Xa])
    n = float(len(A))
    sw = np.ones(len(A)) if sw is None else np.asarray(sw, dtype=float)
    beta = np.zeros(A.shape[1])
    pen = np.ones(len(beta))
    pen[0] = 0.0
    for _ in range(iters):
        p = sigmoid(A @ beta)
        w = np.maximum(p * (1 - p), 1e-6) * sw
        H = (A * w[:, None]).T @ A / n + alpha * np.diag(pen)
        g = A.T @ (sw * (ya - p)) / n - alpha * pen * beta
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def predict(Xa, beta):
    return sigmoid(np.column_stack([np.ones(len(Xa)), Xa]) @ beta)


def roc_auc(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    npos, nneg = y.sum(), (1 - y).sum()
    if npos == 0 or nneg == 0:
        return np.nan
    order = np.argsort(s, kind="mergesort")
    ss, ranks = s[order], np.empty(len(s))
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def stratified_folds(y, k, rng):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    return [(np.setdiff1d(np.arange(len(y)), np.concatenate([pos[f::k], neg[f::k]])),
             np.concatenate([pos[f::k], neg[f::k]])) for f in range(k)]


def oof(X, y, alpha, seeds=N_SEEDS, k=N_FOLDS, sw=None):
    acc = np.zeros(len(y))
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        o = np.zeros(len(y))
        for tr, te in stratified_folds(y, k, rng):
            o[te] = predict(X[te], fit_ridge(X[tr], y[tr], alpha,
                                             sw=None if sw is None else sw[tr]))
        acc += o / seeds
    return acc


def platt(o, y, sw=None):
    """``y ~ 1 + logit(o)``; returns (slope, intercept)."""
    z = logit(o)
    A = np.column_stack([np.ones(len(z)), z])
    sw = np.ones(len(z)) if sw is None else np.asarray(sw, dtype=float)
    b = np.array([0.0, 1.0])
    for _ in range(50):
        p = sigmoid(A @ b)
        w = np.maximum(p * (1 - p), 1e-8) * sw
        step = np.linalg.solve((A * w[:, None]).T @ A, A.T @ (sw * (y - p)))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(b[1]), float(b[0])


def align(z, target_mean):
    """Intercept shift so that the mean of sigmoid(z + d) equals target_mean."""
    lo, hi = -30.0, 30.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if sigmoid(z + mid).mean() < target_mean:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# --------------------------------------------------------------------------- #
# design
# --------------------------------------------------------------------------- #
def build_base_design(df: pd.DataFrame) -> pd.DataFrame:
    c_cols = [c for c in df.columns if c.startswith("c_")]
    X = pd.DataFrame(index=df.index)
    for c in c_cols + KEY_F:
        if c in df.columns:
            X[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(float)
    med = pd.to_numeric(df["medlen"], errors="coerce")
    X["medlen_filled"] = med.fillna(med.median())
    X["medlen_missing"] = med.isna().astype(float)
    for c in NUM_COLS:
        if c in df.columns:
            col = pd.to_numeric(df[c], errors="coerce")
            X[c] = col.fillna(col.median()).astype(float)
    return X


def variant_design(df: pd.DataFrame, base: pd.DataFrame, drop=(), add=()):
    X = base.drop(columns=[c for c in drop if c in base.columns]).copy()
    if "era_fe" in add:
        e = df["era"].astype(str)
        for name in ERAS[:-1]:
            if name != "2015-19":
                X[f"era_{name}"] = (e == name).astype(float)
    if "bg_ntags_capped" in add:
        # Bangumi tag availability only exists inside the matched domain; it is
        # neutralised (set to its matched mean) everywhere else, because at
        # prediction time a work's tag availability is unknown.
        nt = pd.to_numeric(df["bg_n_tags"], errors="coerce").fillna(0.0)
        m = (df["bg_matched"].fillna(0).astype(int) == 1).to_numpy()
        capped = np.minimum(nt.to_numpy(float), 11.0)
        X["bg_ntags_capped"] = np.where(m, capped,
                                        float(capped[m].mean()) if m.any() else 11.0)
    return X
