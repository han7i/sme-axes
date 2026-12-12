# -*- coding: utf-8 -*-
"""Fit the S/E/M axes and emit per-work scores.

    python -m sme.cli fit --features data/vn_features.csv --out out --variants v2_hybrid
    python -m sme.cli fit --features data/vn_features.csv --out out --variants all
    python -m sme.cli fit --features data/vn_features.csv --out out \
        --variants v3_egs --egs-labels data/egs_pov.csv

Variants differ in two independent ways:

* **how the release year enters** (v1 → v2, the Q10/Q11 work);
* **which rows/labels train the M axis** (v3, the Q12 work: ErogameScape
  ``萌えゲー`` POV votes added as a second label source).

E and S are always trained on the Bangumi labels over the matched domain, so
``p_E`` / ``p_S`` are bit-identical across variants; only ``p_M`` moves.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import core, egs

ALPHA = {"E": 0.1, "S": 0.3, "M": 0.1}
TARGET = {"E": "bg_nukige", "S": "bg_story_family", "M": "bg_fei_moe"}
PREVALENCE = {"E": 0.34667, "S": 0.14146, "M": 0.08518}
CUTOFF = 2010
TOP_MIN, MARGIN, A_THR = 0.40, 0.10, 0.50

# --------------------------------------------------------------------------- #
# variants
# --------------------------------------------------------------------------- #
# year entry: "drop" / "add" as before.  M-axis label source (v3): m_labels,
# m_weight and m_year.  m_weight is "equal" (both sources get the same total
# weight), "raw" (natural row counts) or a float (EGS total = f x Bangumi).
VARIANTS = {
    "v1_linear": dict(drop=(), add=()),                                    # baseline
    "v2_noyear": dict(drop=("first_release_year",), add=()),               # Q10 fix 1a (all axes)
    "v2_erafe": dict(drop=("first_release_year",), add=("era_fe",)),       # Q10 fix 1b
    "v2_avail": dict(drop=("first_release_year",), add=("bg_ntags_capped",)),  # Q10 fix 2
    "v2_hybrid": dict(drop=(), add=(),                                     # Q11 recommendation
                      per_axis={"M": dict(drop=("first_release_year",), add=())}),

    # --- Q12: ErogameScape POV labels for M (needs --egs-labels) -----------
    "v3_egs": dict(drop=(), add=(),                                        # unified "moe"
                   m_labels="union", m_weight="equal", m_year=True),
    "v3_egs_w050": dict(drop=(), add=(),                                   # balanced: keeps 97% of v1 AUC
                        m_labels="union", m_weight=0.50, m_year=True),
    "v3_egs_raw": dict(drop=(), add=(),                                    # natural row counts
                       m_labels="union", m_weight="raw", m_year=True),
    "v3_egs_noyear": dict(drop=(), add=(),                                 # flat era profile
                          m_labels="union", m_weight="equal", m_year=False),
    "v3_egs_early": dict(drop=(), add=(),                                  # fill <=2004 only
                         m_labels="early", m_weight="equal", m_year=True),
}

V3 = [v for v, c in VARIANTS.items() if "m_labels" in c]
RECOMMENDED = "v3_egs_w050"


def cfg_for(variant: str, axis: str) -> dict:
    cfg = VARIANTS[variant]
    c = dict(cfg.get("per_axis", {}).get(
        axis, dict(drop=cfg.get("drop", ()), add=cfg.get("add", ()))))
    if axis == "M" and cfg.get("m_year") is False:
        c["drop"] = tuple(c.get("drop", ())) + ("first_release_year",)
    return c


def train_spec(df: pd.DataFrame, matched: np.ndarray, y_egs: np.ndarray | None,
               mcfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Rows / labels / sample weights for the M axis.

    Default (no EGS): the Bangumi matched domain, unweighted — unchanged.
    """
    y_bg = df[TARGET["M"]].fillna(0).to_numpy(float)
    if not mcfg.get("m_labels") or y_egs is None:
        return matched, y_bg[matched], None

    has = ~np.isnan(y_egs)
    if mcfg["m_labels"] == "early":
        early = df["first_release_year"].fillna(9999).to_numpy() <= 2004
        tr = matched | (has & early)
    else:
        tr = matched | has

    y = np.where(matched, y_bg, y_egs)[tr]
    sw = np.ones(int(tr.sum()))
    n_bg, n_eg = int((matched & tr).sum()), int((~matched & tr).sum())
    wt = mcfg["m_weight"]
    if n_eg:
        if wt == "raw":
            pass                                    # natural row counts
        elif wt == "equal":
            sw[~matched[tr]] = n_bg / n_eg
        else:
            sw[~matched[tr]] = float(wt) * n_bg / n_eg
    return tr, y, sw


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #
def fit_axis(df: pd.DataFrame, base: pd.DataFrame, matched: np.ndarray,
             axis: str, variant: str, y_egs: np.ndarray | None = None) -> dict:
    """Fit one axis; returns the full-library p, the coefficients and the design."""
    idx_m = np.flatnonzero(matched)
    cfg = cfg_for(variant, axis)
    mcfg = VARIANTS[variant]
    if axis == "M" and "m_labels" in mcfg:
        tr, y, sw = train_spec(df, matched, y_egs, mcfg)
    else:
        tr = matched
        y = df[TARGET[axis]].fillna(0).to_numpy(float)[matched]
        sw = None

    X = core.variant_design(df, base, **cfg)
    Xa = X.to_numpy(float)
    mu, sd = Xa[idx_m].mean(0), Xa[idx_m].std(0)
    sd[sd == 0] = 1.0
    Xz = (Xa - mu) / sd

    tr_idx = np.flatnonzero(tr)
    Xtr = Xz[tr_idx]
    alpha = ALPHA[axis]
    o = core.oof(Xtr, y, alpha, sw=sw)
    in_m = matched[tr_idx]
    slope, inter = core.platt(o[in_m], y[in_m], sw=None if sw is None else sw[in_m])
    beta = core.fit_ridge(Xtr, y, alpha, sw=sw)

    p_all = core.sigmoid(inter + slope * core.logit(core.predict(Xz, beta)))
    y_bg_m = df[TARGET["M"] if axis == "M" else TARGET[axis]].fillna(0).to_numpy(float)
    shift = core.align(core.logit(p_all[idx_m]), y_bg_m[idx_m].mean())
    return dict(p=core.sigmoid(core.logit(p_all) + shift), beta=beta,
                cols=list(X.columns), mu=mu, sd=sd,
                oof_cal=core.sigmoid(inter + slope * core.logit(o)),
                tr_idx=tr_idx, y=y, sw=sw, alpha=alpha, slope=slope, inter=inter)


def axis_metrics(df: pd.DataFrame, matched: np.ndarray, axis: str, fit: dict,
                 variant: str, clean: np.ndarray) -> dict:
    pos_of = {i: k for k, i in enumerate(fit["tr_idx"])}
    idx_m = np.flatnonzero(matched)
    y_bg = df[TARGET[axis]].fillna(0).to_numpy(float)
    oc = fit["oof_cal"]
    return dict(
        variant=variant, axis=axis, alpha=fit["alpha"],
        platt_slope=fit["slope"], platt_inter=fit["inter"],
        year_coef=(float(fit["beta"][fit["cols"].index("first_release_year") + 1])
                   if "first_release_year" in fit["cols"] else np.nan),
        auc_clean=core.roc_auc(y_bg[clean], oc[[pos_of[i] for i in clean]]),
        auc_matched=core.roc_auc(y_bg[idx_m], oc[[pos_of[i] for i in idx_m]]),
        train_rows=int(len(fit["y"])), pos=int(fit["y"].sum()),
    )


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


# --------------------------------------------------------------------------- #
def cmd_fit(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.features)
    df["era"] = df["first_release_year"].map(core.era_of)
    df["has18"] = pd.to_numeric(df["has18"], errors="coerce")
    matched = (df["bg_matched"].fillna(0).astype(int) == 1).to_numpy()
    is18 = (df["has18"] == 1).to_numpy()
    clean = np.flatnonzero(matched
                           & (df["bg_n_tags"].fillna(0).to_numpy() >= 1)
                           & (df["bg_n_tags"].fillna(0).to_numpy() < 11))

    variants = list(VARIANTS) if args.variants == "all" else args.variants.split(",")
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"unknown variant {v!r}; choose from {list(VARIANTS)} or 'all'")

    # EGS labels: only loaded when a v3 variant is requested.  The file path
    # defaults to data/egs_pov.csv next to the features table.
    y_egs, egs_info = None, None
    if any(v in V3 for v in variants):
        path = Path(args.egs_labels) if args.egs_labels else \
            Path(args.features).parent / "egs_pov.csv"
        if not path.exists():
            raise SystemExit(
                f"v3 变体需要 EGS 标签表（{path}）。先跑 scripts/build_egs_pov.py，"
                "或用 --egs-labels 指定。")
        labels = egs.load(path, args.egs_moe_min, args.egs_pov_min)
        y_egs = egs.attach(df, labels)
        egs_info = dict(path=str(path), moe_min=args.egs_moe_min,
                        pov_min=args.egs_pov_min, **egs.summarise(y_egs))

    print(f"[data] {len(df)} works, matched={int(matched.sum())}"
          + (f", egs={egs_info['labelled']} (pos={egs_info['pos']})"
             if egs_info else ""), file=sys.stderr)

    base = core.build_base_design(df)
    metrics, ceiling, profile, dose, label_rows = [], [], [], [], []

    for v in variants:
        mcfg = VARIANTS[v]
        P, fits = {}, {}
        for axis in ["E", "S", "M"]:
            fits[axis] = fit_axis(df, base, matched, axis, v,
                                  y_egs if axis == "M" else None)
            P[axis] = fits[axis]["p"]
            metrics.append(axis_metrics(df, matched, axis, fits[axis], v, clean))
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

    # dose response: mean M-positive content (Bangumi domain, for comparability
    # with v1/v2), only the release year moves
    pos = matched & (df[TARGET["M"]].fillna(0).to_numpy() == 1)
    vec = base[pos].mean()
    idx_m_all = np.flatnonzero(matched)
    years = [1992, 1995, 1998, 2000, 2003, 2006, 2010, 2015, 2020]
    for v in variants:
        cfg = cfg_for(v, "M")
        Xall = core.variant_design(df, base, **cfg).to_numpy(float)
        mu, sd = Xall[idx_m_all].mean(0), Xall[idx_m_all].std(0)
        sd[sd == 0] = 1.0
        if v in V3:
            tr, yM, sw = train_spec(df, matched, y_egs, VARIANTS[v])
            tr = np.flatnonzero(tr)
        else:
            tr = idx_m_all
            yM, sw = df[TARGET["M"]].fillna(0).to_numpy(float)[matched], None
        beta = core.fit_ridge(((Xall - mu) / sd)[tr], yM, ALPHA["M"], sw=sw)
        cols = core.variant_design(df, base, **cfg).columns
        for yr in years:
            row = pd.DataFrame([vec])
            row["era"] = core.era_of(yr)
            row["bg_matched"] = 1
            row["bg_n_tags"] = 11
            if "first_release_year" in row.columns:
                row["first_release_year"] = float(yr)
            xr = core.variant_design(row, row[base.columns], **cfg)
            xr = xr.reindex(columns=cols).fillna(0.0).to_numpy(float)
            dose.append(dict(variant=v, year=yr,
                             p_M=float(core.predict(((xr - mu) / sd), beta)[0])))

    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False, encoding="utf-8")
    pd.DataFrame(ceiling).to_csv(out / "ceiling.csv", index=False, encoding="utf-8")
    pd.DataFrame(profile).to_csv(out / "era_profile.csv", index=False, encoding="utf-8")
    pd.DataFrame(dose).to_csv(out / "dose_response.csv", index=False, encoding="utf-8")
    pd.DataFrame(label_rows).to_csv(out / "labels.csv", index=False, encoding="utf-8")
    (out / "run.json").write_text(json.dumps(
        dict(features=str(args.features), variants=variants, alpha=ALPHA,
             prevalence=PREVALENCE, cutoff=CUTOFF, top_min=TOP_MIN,
             margin=MARGIN, a_thr=A_THR, n_works=len(df),
             n_matched=int(matched.sum()), egs=egs_info,
             recommended=RECOMMENDED), indent=2, ensure_ascii=False),
        encoding="utf-8")

    met = pd.DataFrame(metrics)
    print(met.round(4).to_string(index=False))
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
                   help="comma list, or 'all' (v3_* need --egs-labels)")
    f.add_argument("--egs-labels", default=None,
                   help="EGS POV table (default: <features dir>/egs_pov.csv)")
    f.add_argument("--egs-moe-min", type=int, default=egs.MOE_MIN,
                   help=f"萌えゲー votes for a positive (default {egs.MOE_MIN})")
    f.add_argument("--egs-pov-min", type=int, default=egs.POV_MIN,
                   help=f"POV votes for an informed negative (default {egs.POV_MIN})")
    f.set_defaults(func=cmd_fit)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
