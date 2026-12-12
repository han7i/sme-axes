# -*- coding: utf-8 -*-
"""ErogameScape POV labels for the M axis (the `v3_*` variants).

Why EGS
-------
Bangumi's ``废萌`` tag has almost no domain before ~2005 (6 positives <=2004
in the matched set), so the M model's linear year term was fitting *label
availability* (docs/REPORT_8, docs/SME_CALC.md §8).  ErogameScape runs its own
tagging system ("POV") since 2002-06; its ``萌えゲー`` POV supplies
contemporaneous positives exactly where Bangumi is blind:

    1,081 works with >=3 萌えゲー votes (190 of them <=2004, vs Bangumi's 6)
    plus 5,674 "informed negatives" (0 萌え票 but >=20 POV votes overall)

Label rule
----------
    positive   moe votes >= MOE_MIN              (default 3)
    negative   moe votes == 0 and POV votes >= POV_MIN   (default 20)
    abstain    everything else -> NOT used for training (not a negative!)

That last line is the main methodological gain over the Bangumi-only setup,
which records "no tag" as a negative and therefore mixes "has no such content"
with "nobody tagged it".

Input file format (``scripts/build_egs_pov.py`` writes it):

    vid,egs_moe,egs_pov
    v4,64,9716
    ...

Both label-agreement (Cohen's kappa 0.259 against ``bg_fei_moe``) and the full
8-variant sweep live in the scenario_moe project (doc/REPORT_9.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MOE_POV_ID = 33          # 「萌えゲー」in povlist
MOE_MIN, POV_MIN = 3, 20  # defaults; grid-tested in REPORT_9 §9

REQUIRED = ("vid", "egs_moe", "egs_pov")


def derive_labels(moe, pov, moe_min: int = MOE_MIN, pov_min: int = POV_MIN):
    """(moe votes, POV votes) -> 1.0 / 0.0 / NaN (abstain). Pure function."""
    moe = np.asarray(moe, dtype=float)
    pov = np.asarray(pov, dtype=float)
    pos = moe >= moe_min
    neg = (moe == 0) & (pov >= pov_min)
    return np.where(pos, 1.0, np.where(neg, 0.0, np.nan))


def load(path: str | Path, moe_min: int = MOE_MIN, pov_min: int = POV_MIN) -> pd.DataFrame:
    """Read the EGS POV table and attach ``y_egs``. One row per VN."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: 缺列 {missing}（需要 vid,egs_moe,egs_pov）")
    df = df.dropna(subset=["vid"]).copy()
    df["vid"] = df["vid"].astype(str)
    df["egs_moe"] = pd.to_numeric(df["egs_moe"], errors="coerce").fillna(0.0)
    df["egs_pov"] = pd.to_numeric(df["egs_pov"], errors="coerce").fillna(0.0)
    df["y_egs"] = derive_labels(df["egs_moe"], df["egs_pov"], moe_min, pov_min)
    return df[["vid", "egs_moe", "egs_pov", "y_egs"]].drop_duplicates("vid")


def attach(features: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    """Align ``y_egs`` onto ``features`` rows (order preserved). NaN = no label."""
    m = features[["vid"]].astype(str).merge(labels, on="vid", how="left")
    if len(m) != len(features):
        raise SystemExit("EGS 标签表里 vid 重复，无法按行对齐")
    return m["y_egs"].to_numpy(dtype=float)


def summarise(y_egs: np.ndarray) -> dict:
    """Counts for the log line / run.json."""
    has = ~np.isnan(y_egs)
    return dict(labelled=int(has.sum()), pos=int(np.nansum(y_egs == 1)),
                neg=int(np.nansum(y_egs == 0)), abstain=int((~has).sum()))
