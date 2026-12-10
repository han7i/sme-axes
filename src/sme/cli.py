# -*- coding: utf-8 -*-
"""Fit the S/E/M axes on Bangumi-calibrated labels and emit per-work scores.

    python -m sme.cli fit --features data/vn_features.csv --out out --variants v2_hybrid
    python -m sme.cli fit --features data/vn_features.csv --out out --variants all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import core

ALPHA = {"E": 0.1, "S": 0.3, "M": 0.1}
TARGET = {"E": "bg_nukige", "S": "bg_story_family", "M": "bg_fei_moe"}
PREVALENCE = {"E": 0.34667, "S": 0.14146, "M": 0.08518}
CUTOFF = 2010
TOP_MIN, MARGIN, A_THR = 0.40, 0.10, 0.50

# Only the way the release date enters differs between variants.
VARIANTS = {
    "v1_linear": dict(drop=(), add=()),                                    # baseline
    "v2_noyear": dict(drop=("first_release_year",), add=()),               # Q10 fix 1a (all axes)
    "v2_erafe": dict(drop=("first_release_year",), add=("era_fe",)),       # Q10 fix 1b
    "v2_avail": dict(drop=("first_release_year",), add=("bg_ntags_capped",)),  # Q10 fix 2
    "v2_hybrid": dict(drop=(), add=(),                                     # recommended
                      per_axis={"M": dict(drop=("first_release_year",), add=())}),
}


def cfg_for(variant: str, axis: str) -> dict:
    cfg = VARIANTS[variant]
    return cfg.get("per_axis", {}).get(
        axis, dict(drop=cfg.get("drop", ()), add=cfg.get("add", ())))


def fit_variant(df: pd.DataFrame, base: pd.DataFrame, matched: np.ndarray,
                variant: str) -> tuple[dict, list]:
    idx_m = np.flatnonzero(matched)
    clean = np.flatnonzero(matched
                           & (df["bg_n_tags"].fillna(0).to_numpy() >= 1)
                           & (df["bg_n_tags"].fillna(0).to_numpy() < 11))
    row_of = {i: k for k, i in enumerate(idx_m)}
    P, rows = {}, []
    for axis in ["E", "S", "M"]:
        X = core.variant_design(df, base, **cfg_for(variant, axis))
        Xa = X.to_numpy(float)
        mu, sd = Xa[idx_m].mean(0), Xa[idx_m].std(0)
        sd[sd == 0] = 1.0
        Xz = (Xa - mu) / sd
        Xm = Xz[idx_m]

        y_all = df[TARGET[axis]].fillna(0).to_numpy(float)
        y = y_all[idx_m]
        alpha = ALPHA[axis]
        o = core.oof(Xm, y, alpha)
        slope, inter = core.platt(o, y)
        beta = core.fit_ridge(Xm, y, alpha)
        p_all = core.sigmoid(inter + slope * core.logit(core.predict(Xz, beta)))
        shift = core.align(core.logit(p_all[idx_m]), y.mean())
        P[axis] = core.sigmoid(core.logit(p_all) + shift)

        oof_cal = core.sigmoid(inter + slope * core.logit(o))
        rows.append(dict(
            variant=variant, axis=axis, alpha=alpha,
            platt_slope=slope, platt_inter=inter,
            year_coef=(float(beta[list(X.columns).index("first_release_year") + 1])
                       if "first_release_year" in X.columns else np.nan),
            auc_clean=core.roc_auc(y_all[clean], oof_cal[[row_of[i] for i in clean]]),
            auc_matched=core.roc_auc(y, oof_cal),
        ))
    return P, rows


def shares(P: dict) -> np.ndarray:
    M = np.column_stack([P[a] for a in ["E", "S", "M"]])
    tot = M.sum(1)
    tot[tot <= 0] = 1.0
    return M / tot[:, None]


def dominant(G: np.ndarray, top_min=TOP_MIN, margin=MARGIN) -> np.ndarray:
    lab = np.array(["E", "S", "M"], dtype=object)[G.argmax(1)]
    mx, gap = G.max(1), G.max(1) - np.sort(G, 1)[:, -2]
    lab[(mx < top_min) | (gap < margin)] = "mixed"
    return lab


def cmd_fit(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.features)
    df["era"] = df["first_release_year"].map(core.era_of)
    df["has18"] = pd.to_numeric(df["has18"], errors="coerce")
    matched = (df["bg_matched"].fillna(0).astype(int) == 1).to_numpy()
    is18 = (df["has18"] == 1).to_numpy()
    print(f"[data] {len(df)} works, matched={int(matched.sum())}", file=sys.stderr)

    base = core.build_base_design(df)
    variants = list(VARIANTS) if args.variants == "all" else args.variants.split(",")

    metrics, ceiling, profile, dose, label_rows = [], [], [], [], []
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from {list(VARIANTS)} or 'all'")
        P, rows = fit_variant(df, base, matched, v)
        metrics += rows
        G = shares(P)

        scores = pd.DataFrame({"vid": df["vid"], "era": df["era"], "has18": df["has18"]})
        for j, a in enumerate(["E", "S", "M"]):
            scores[f"p_{a}"] = np.round(P[a], 6)
            scores[f"g_{a}"] = np.round(G[:, j], 6)
        for j, a in enumerate(["E", "S", "M"]):     # era-internal percentile
            r = np.full(len(df), np.nan)
            for e in core.ERAS:
                m = (df["era"] == e).to_numpy() & is18
                if m.sum():
                    r[m] = pd.Series(G[m, j]).rank(pct=True).to_numpy()
            scores[f"pr_{a}"] = np.round(r, 4)
        scores.to_csv(out / f"scores_{v}.csv", index=False, encoding="utf-8")

        for e in core.ERAS:
            m = (df["era"] == e).to_numpy()
            if not m.any():
                continue
            m18 = m & is18
            ceiling.append(dict(variant=v, era=e, n=int(m.sum()), n_18=int(m18.sum()),
                                **{f"max_p_{a}": float(P[a][m].max()) for a in "ESM"}))
            lab = dominant(G[m18]) if m18.any() else np.array([])
            profile.append(dict(variant=v, era=e, n_18=int(m18.sum()),
                                mean_p_M=float(P["M"][m].mean()),
                                share_pM_ge_010=float((P["M"][m] >= .10).mean()),
                                share_M_dom=float((lab == "M").mean()) if len(lab) else np.nan,
                                share_S_dom=float((lab == "S").mean()) if len(lab) else np.nan,
                                share_E_dom=float((lab == "E").mean()) if len(lab) else np.nan))
        lab18 = dominant(G[is18])
        s = pd.Series(lab18).value_counts()
        label_rows.append(dict(variant=v, **{k: int(s.get(k, 0))
                                             for k in ["E", "S", "M", "mixed"]}))
        print(f"[{v}] done", file=sys.stderr)

    # dose response: mean M-positive content, only the year moves
    pos = matched & (df[TARGET["M"]].fillna(0).to_numpy() == 1)
    vec = base[pos].mean()
    idx_m = np.flatnonzero(matched)
    yM = df[TARGET["M"]].fillna(0).to_numpy(float)
    for v in variants:
        Xv = core.variant_design(df, base, **cfg_for(v, "M"))
        Xa = Xv.to_numpy(float)
        mu, sd = Xa[idx_m].mean(0), Xa[idx_m].std(0)
        sd[sd == 0] = 1.0
        beta = core.fit_ridge(((Xa - mu) / sd)[idx_m], yM[idx_m], ALPHA["M"])
        for yr in [1992, 1995, 1998, 2000, 2003, 2006, 2010, 2015, 2020]:
            row = pd.DataFrame([vec])
            row["era"] = core.era_of(yr)
            row["bg_matched"] = 1
            row["bg_n_tags"] = 11
            if "first_release_year" in row.columns:
                row["first_release_year"] = float(yr)
            xr = core.variant_design(row, row[base.columns], **cfg_for(v, "M")).iloc[0]
            xr = xr.reindex(Xv.columns).fillna(0.0).to_numpy(float)
            dose.append(dict(variant=v, year=yr,
                             p_M=float(core.predict(((xr - mu) / sd)[None, :], beta)[0])))

    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(ceiling).to_csv(out / "ceiling.csv", index=False, encoding="utf-8")
    pd.DataFrame(profile).to_csv(out / "era_profile.csv", index=False, encoding="utf-8")
    pd.DataFrame(dose).to_csv(out / "dose_response.csv", index=False, encoding="utf-8")
    pd.DataFrame(label_rows).to_csv(out / "labels.csv", index=False, encoding="utf-8")
    (out / "run.json").write_text(json.dumps(
        dict(features=str(args.features), variants=variants, alpha=ALPHA,
             prevalence=PREVALENCE, cutoff=CUTOFF, top_min=TOP_MIN,
             margin=MARGIN, a_thr=A_THR, n_works=len(df),
             n_matched=int(matched.sum())), indent=2, ensure_ascii=False),
        encoding="utf-8")

    print(pd.DataFrame(metrics).round(4).to_string(index=False))
    print("\nmax p_M by era\n",
          pd.DataFrame(ceiling).pivot(index="era", columns="variant", values="max_p_M")
          .reindex(core.ERAS).round(3).to_string())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="sme", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit axes and write per-work scores")
    f.add_argument("--features", required=True,
                   help="vn_features.csv (one row per VN, see docs/SME_CALC.md)")
    f.add_argument("--out", default="out")
    f.add_argument("--variants", default="v2_hybrid",
                   help="comma list, or 'all'")
    f.set_defaults(func=cmd_fit)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
