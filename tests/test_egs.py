# -*- coding: utf-8 -*-
"""Self-checks for the EGS label layer and the v3 variants.  No data, no network.

    python tests/test_egs.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sme import cli, core, egs  # noqa: E402


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "vid": [f"v{i}" for i in range(n)],
        "medlen": 600.0,
        "has18": np.ones(n),
        "has_non18": np.zeros(n),
        "all_ages": np.zeros(n),
        "rel_unknown": np.zeros(n),
        "has_console": np.zeros(n),
        "sexual_share": rng.random(n),
        "n_chars": rng.integers(1, 20, n),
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
    for t in ["nukige", "drama", "romance"]:
        df[f"c_{t}"] = rng.random(n)
    for f in core.KEY_F:
        df[f] = rng.integers(0, 2, n).astype(float)
    return df


def test_derive_labels():
    moe = [0, 0, 1, 3, 5, 0, 0]
    pov = [0, 25, 100, 100, 2, 19, 20]
    y = egs.derive_labels(moe, pov)
    #             ^0/25 ok neg   ^0/19 abstain     ^0/20 neg
    assert y[1] == 0.0 and y[6] == 0.0
    assert np.isnan(y[0])            # no votes at all -> abstain, not negative
    assert np.isnan(y[2])            # 1 萌票 but below MOE_MIN
    assert y[3] == 1.0 and y[4] == 1.0
    assert np.isnan(y[5])
    # thresholds are parameters, not constants
    y2 = egs.derive_labels(moe, pov, moe_min=1, pov_min=10)
    assert y2[2] == 1.0 and y2[5] == 0.0


def test_label_file_and_attach():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "egs_pov.csv"
        p.write_text("vid,egs_moe,egs_pov\nv1,5,100\nv2,0,50\nv3,1,3\n",
                     encoding="utf-8")
        lab = egs.load(p)
        assert list(lab.vid) == ["v1", "v2", "v3"]
        assert lab.y_egs.iloc[0] == 1.0 and lab.y_egs.iloc[1] == 0.0
        assert np.isnan(lab.y_egs.iloc[2])

        feats = pd.DataFrame({"vid": ["v3", "v0", "v1"]})   # order differs, v0 missing
        y = egs.attach(feats, lab)
        assert len(y) == 3
        assert np.isnan(y[0]) and np.isnan(y[1]) and y[2] == 1.0

        s = egs.summarise(y)
        assert s == dict(labelled=1, pos=1, neg=0, abstain=2)


def test_weights_are_bit_identical_when_one():
    X = np.random.default_rng(1).normal(size=(120, 3))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(float)
    b0 = core.fit_ridge(X, y, 0.3)
    b1 = core.fit_ridge(X, y, 0.3, sw=np.ones(len(y)))
    assert np.array_equal(b0, b1)              # not just close: identical

    o0 = core.oof(X, y, 0.3, seeds=1)
    o1 = core.oof(X, y, 0.3, seeds=1, sw=np.ones(len(y)))
    assert np.array_equal(o0, o1)

    p0 = core.platt(o0, y)
    p1 = core.platt(o0, y, sw=np.ones(len(y)))
    assert p0 == p1

    # a real weight vector must change the fit
    b2 = core.fit_ridge(X, y, 0.3, sw=np.linspace(0.2, 3.0, len(y)))
    assert not np.allclose(b0, b2)


def test_train_spec():
    df = _toy()
    matched = (df.bg_matched == 1).to_numpy()
    rng = np.random.default_rng(7)
    y_egs = np.where(rng.random(len(df)) < 0.5, 1.0, np.nan)
    y_egs[rng.random(len(df)) < 0.3] = 0.0

    # non-EGS variants are untouched
    tr, y, sw = cli.train_spec(df, matched, y_egs, cli.VARIANTS["v1_linear"])
    assert tr.sum() == matched.sum() and sw is None
    assert np.array_equal(y, df.bg_fei_moe.to_numpy(float)[matched])

    # union: every labelled row joins, and each source gets equal total weight
    mcfg = cli.VARIANTS["v3_egs"]
    tr, y, sw = cli.train_spec(df, matched, y_egs, mcfg)
    assert tr.sum() == (matched | ~np.isnan(y_egs)).sum()
    n_bg, n_eg = int((matched & tr).sum()), int((~matched & tr).sum())
    assert np.isclose(sw[~matched[tr]].sum(), sw[matched[tr]].sum())
    assert np.allclose(sw[~matched[tr]], n_bg / n_eg)

    # raw: natural counts
    _, _, sw_raw = cli.train_spec(df, matched, y_egs, cli.VARIANTS["v3_egs_raw"])
    assert np.all(sw_raw == 1.0)

    # early: only <=2004 EGS rows
    tr_e, _, _ = cli.train_spec(df, matched, y_egs, cli.VARIANTS["v3_egs_early"])
    early = df.first_release_year <= 2004
    assert tr_e.sum() == (matched | (~np.isnan(y_egs) & early)).sum()
    assert not (tr_e & ~matched & ~early).any()


def test_v3_design_drops_year_only_for_m():
    c_m = cli.cfg_for("v3_egs_noyear", "M")
    c_e = cli.cfg_for("v3_egs_noyear", "E")
    assert "first_release_year" in c_m["drop"]
    assert "first_release_year" not in c_e.get("drop", ())
    # v3_egs keeps the year term
    assert "first_release_year" not in cli.cfg_for("v3_egs", "M").get("drop", ())


def test_variant_registry():
    assert set(cli.V3) == {v for v in cli.VARIANTS if v.startswith("v3_")}
    assert cli.RECOMMENDED in cli.VARIANTS
    # E/S must be untouched by v3 variants: no per_axis / m_* keys leaking
    for v in cli.V3:
        assert cli.cfg_for(v, "E")["drop"] == ()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all checks passed")
