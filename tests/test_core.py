# -*- coding: utf-8 -*-
"""Self-checks that need no data: shapes, numerics, label rules.

    python tests/test_core.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sme import core  # noqa: E402
from sme.cli import dominant, shares  # noqa: E402


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "vid": [f"v{i}" for i in range(n)],
        "medlen": rng.choice([np.nan, 600.0, 1200.0], n),
        "has18": rng.integers(0, 2, n).astype(float),
        "has_non18": rng.integers(0, 2, n).astype(float),
        "all_ages": rng.integers(0, 2, n).astype(float),
        "rel_unknown": rng.integers(0, 2, n).astype(float),
        "has_console": rng.integers(0, 2, n).astype(float),
        "sexual_share": rng.random(n),
        "n_chars": rng.integers(0, 20, n),
        "n_female_main": rng.integers(0, 5, n),
        "n_tags_pos": rng.integers(0, 40, n),
        "first_release_year": rng.integers(1990, 2025, n),
        "bg_matched": rng.integers(0, 2, n),
        "bg_n_tags": rng.integers(0, 12, n),
        "bg_nukige": rng.integers(0, 2, n),
        "bg_story_family": rng.integers(0, 2, n),
        "bg_fei_moe": rng.integers(0, 2, n),
        "bg_allages": rng.integers(0, 2, n),
    })
    for t in ["nukige", "drama", "romance", "comedy", "highschool"]:
        df[f"c_{t}"] = rng.random(n)
    for f in core.KEY_F:
        df[f] = rng.integers(0, 2, n).astype(float)
    return df


def test_design_shape():
    df = _toy()
    base = core.build_base_design(df)
    # 5 c_* + 30 f_* + 2 medlen + 10 NUM = 47 in the toy frame
    assert base.shape[1] == 5 + len(core.KEY_F) + 2 + len(core.NUM_COLS), base.shape
    assert not base.isna().any().any()
    v = core.variant_design(df.assign(era=df.first_release_year.map(core.era_of)),
                            base, **{"drop": ("first_release_year",), "add": ()})
    assert "first_release_year" not in v.columns
    assert v.shape[1] == base.shape[1] - 1


def test_ridge_separates():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    beta = core.fit_ridge(X, y, alpha=0.01)
    p = core.predict(X, beta)
    assert core.roc_auc(y, p) > 0.95
    assert np.all((p > 0) & (p < 1))


def test_platt_and_align():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, 400)
    y = (p + rng.normal(0, 0.2, 400) > 0.5).astype(float)
    a, b = core.platt(p, y)
    cal = core.sigmoid(b + a * core.logit(p))
    assert abs(cal.mean() - y.mean()) < 0.05
    z = core.logit(cal)
    d = core.align(z, 0.20)
    assert abs(core.sigmoid(z + d).mean() - 0.20) < 1e-6


def test_shares_and_labels():
    P = {"E": np.array([0.9, 0.1, 0.34, 0.0]),
         "S": np.array([0.05, 0.8, 0.33, 0.0]),
         "M": np.array([0.05, 0.1, 0.33, 0.0])}
    G = shares(P)
    assert np.allclose(G.sum(1)[:3], 1.0)               # last row is all-zero input
    assert np.allclose(G[3], 0.0)                       # guarded, not nan
    assert G[2].max() - np.sort(G[2])[-2] < 0.10        # tie -> mixed
    lab = dominant(G)
    assert list(lab[:3]) == ["E", "S", "mixed"]
    assert lab[3] == "mixed"                            # 0/0 -> guarded, not nan


def test_era_bins():
    assert core.era_of(1994) == "<=1994"
    assert core.era_of(2020) == ">=2020"
    assert core.era_of(float("nan")) == "NA"
    assert len(core.ERAS) == 7


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all checks passed")
