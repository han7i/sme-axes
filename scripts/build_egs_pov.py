#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build ``data/egs_pov.csv`` -- per-VN ErogameScape POV vote counts.

This is the data step behind the ``v3_*`` variants: it fetches, from the
ErogameScape "SQL for erogamer" endpoint, how many POV (tag) votes each EGS
game has and how many of those are on 「萌えゲー」 (POV id 33), then keys the
result to the VNDB id so ``sme.cli`` can join it to ``vn_features.csv``.

Output::

    vid,egs_moe,egs_pov
    v4,64,9716
    ...

One row per VN.  EGS has several entries per VN (platforms / re-releases), so
the entry with the most POV votes is kept as the representative.

Requirements (only needed for this script, not for fitting)
----------------------------------------------------------
    pip install beautifulsoup4 curl_cffi playwright
    # plus a local Edge/Chrome for the first Cloudflare handshake

Deliberately stdlib-only otherwise, so it runs in whatever interpreter has the
EGS client (no pandas needed).

Access notes (Cloudflare challenge, cf_clearance reuse, 10-second query limit)
are in docs/EGS_SQL.md.  Three light queries are used instead of one big join
so each stays well under the server-side execution limit.

Usage
-----
    python scripts/build_egs_pov.py                 # -> data/egs_pov.csv
    python scripts/build_egs_pov.py --bootstrap     # force a new browser session
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUERIES = HERE / "queries"
sys.path.insert(0, str(HERE))

import egs_sql  # noqa: E402  同目录的 EGS 客户端


def run(name: str) -> tuple[list[str], list[list[str]]]:
    sql = (QUERIES / name).read_text(encoding="utf-8")
    cols, rows = egs_sql.query(sql)
    print(f"[q] {name:<24} rows={len(rows)}", file=sys.stderr)
    return cols, rows


def to_int(s: str) -> int:
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "data" / "egs_pov.csv"))
    ap.add_argument("--bootstrap", action="store_true",
                    help="重建 Cloudflare 会话（会弹出一次浏览器）")
    args = ap.parse_args()

    if args.bootstrap or not egs_sql._load_session():
        egs_sql.bootstrap_session(headed=True)

    _, rows = run("egs_pov_ids.sql")             # id, vndb
    vid_of = {to_int(r[0]): r[1].strip() for r in rows}

    _, rows = run("egs_pov_totals.sql")          # game, egs_pov
    pov_of = {to_int(r[0]): to_int(r[1]) for r in rows}

    _, rows = run("egs_pov_moe.sql")             # game, egs_moe
    moe_of = {to_int(r[0]): to_int(r[1]) for r in rows}

    # one EGS entry per VN: keep the one with the most POV votes
    best: dict[str, tuple[int, int]] = {}
    for game, pov in pov_of.items():
        vid = vid_of.get(game)
        if not vid:
            continue
        moe = moe_of.get(game, 0)
        if vid not in best or pov > best[vid][1]:
            best[vid] = (moe, pov)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vid", "egs_moe", "egs_pov"])
        for vid in sorted(best, key=lambda v: (len(v), v)):
            moe, pov = best[vid]
            w.writerow([vid, moe, pov])

    n_pos = sum(1 for m, _ in best.values() if m >= 3)
    print(f"[out] {len(best):,} VN -> {out}", file=sys.stderr)
    print(f"      POV votes total {sum(p for _, p in best.values()):,} | "
          f"萌えゲー votes {sum(m for m, _ in best.values()):,} | "
          f"with >=3 萌え {n_pos:,}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
