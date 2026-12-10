#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a high-confidence Bangumi subject -> VNDB VN mapping.

Inputs
------
--vndb                vndb.duckdb      (vn, vn_titles, vn_release_bounds)
--bangumi             galgame.duckdb   (galgame_subject: id, name, vndb_id)
--subject-jsonlines   optional; Bangumi's raw subject.jsonlines, used only for
                      name_cn / infobox aliases.  Without it, matching relies on
                      the direct vndb_id link plus VNDB titles.

Output
------
<out>/bangumi_map.csv   subject_id, bg_name, vid, method, confidence,
                        bg_date_year, vn_year

Method
------
1. The direct VNDB link from the infobox (vndb_id) is the primary signal.  A few
   links point to the series original while the Bangumi entry is a fandisc or
   remake; if a normalized title exactly matches another VN whose release year is
   within +/-2 of the Bangumi date, and the linked VN is farther away, correct to
   the title match (method=link_corrected).
2. Subjects without a link are matched on normalized name / name_cn / aliases
   against VNDB title / latin / alias.  Multiple candidates are disambiguated by
   release-year proximity; unresolvable ones are dropped.

Data sources
------------
VNDB dumps      https://vndb.org/d14
Bangumi Archive https://github.com/bangumi/Archive
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import duckdb
import pandas as pd


def norm(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s).casefold().strip()
    return re.sub(r"\s+", "", s)


def parse_raw_dump(path: Path) -> dict:
    """id -> {name, name_cn, aliases, date_year} for Galgame subjects."""
    out = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            o = json.loads(line)
            if o.get("type") != 4 or "Galgame" not in (o.get("meta_tags") or []):
                continue
            ib = o.get("infobox") or ""
            if not isinstance(ib, str):
                ib = str(ib)
            aliases = []
            m = re.search(r"\|别名=\{(.*?)\}", ib, re.S)
            if m:
                aliases = [x.strip() for x in re.findall(r"\[([^\[\]]+)\]", m.group(1))]
            year = None
            mm = re.match(r"(\d{4})", o.get("date") or "")
            if mm:
                year = int(mm.group(1))
            out[int(o["id"])] = {"name": o.get("name") or "",
                                 "name_cn": o.get("name_cn") or "",
                                 "aliases": aliases, "date_year": year}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vndb", required=True, help="vndb.duckdb")
    ap.add_argument("--bangumi", required=True, help="galgame.duckdb")
    ap.add_argument("--subject-jsonlines", default=None,
                    help="optional Bangumi subject.jsonlines (aliases / name_cn)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bg = duckdb.connect(str(args.bangumi), read_only=True)
    bg.execute(f"SET threads={int(args.threads)}")
    subjects = bg.execute("SELECT id, name, vndb_id FROM galgame_subject ORDER BY id").fetchall()
    bg.close()

    raw = {}
    if args.subject_jsonlines:
        raw = parse_raw_dump(Path(args.subject_jsonlines))
    for sid, name, _ in subjects:
        if sid in raw and not raw[sid]["name"]:
            raw[sid]["name"] = name

    vndb = duckdb.connect(str(args.vndb), read_only=True)
    vndb.execute(f"SET threads={int(args.threads)}")
    vn_set = {r[0] for r in vndb.execute("SELECT id FROM vn").fetchall()}
    vn_year = dict(vndb.execute(
        "SELECT vid, first_release_year FROM vn_release_bounds").fetchall())
    title_idx: dict[str, set[str]] = defaultdict(set)
    for vid, title, latin in vndb.execute("SELECT id, title, latin FROM vn_titles").fetchall():
        for x in (title, latin):
            k = norm(x)
            if k:
                title_idx[k].add(vid)
    for vid, alias in vndb.execute(
            "SELECT id, alias FROM vn WHERE alias IS NOT NULL AND alias<>''").fetchall():
        for x in re.split(r"[,\n]", alias):
            k = norm(x)
            if k:
                title_idx[k].add(vid)
    vndb.close()

    rows = []
    stats = defaultdict(int)
    for sid, name, vndb_id in subjects:
        r = raw.get(sid) or {"name": name, "name_cn": "", "aliases": [], "date_year": None}
        bg_year = r.get("date_year")
        cand_by_title: set[str] = set()
        cand_by_alias: set[str] = set()
        for x in (name, r.get("name_cn")):
            k = norm(x)
            if k and k in title_idx:
                cand_by_title |= title_idx[k]
        for x in r.get("aliases") or []:
            k = norm(x)
            if k and k in title_idx:
                cand_by_alias |= title_idx[k]

        method, vid = None, None
        if vndb_id and vndb_id in vn_set:
            vid, method = vndb_id, "link"
            if cand_by_title and vid not in cand_by_title:
                def dist(c):
                    y = vn_year.get(c)
                    if bg_year is None or y is None:
                        return 99
                    return abs(y - bg_year)

                best = min(cand_by_title, key=dist)
                if dist(best) <= 2 and dist(vid) > 2:
                    vid, method = best, "link_corrected"
        elif cand_by_title or cand_by_alias:
            cand = cand_by_title | cand_by_alias
            if len(cand) == 1:
                vid = next(iter(cand))
                method = "title" if cand_by_title else "alias"
            elif bg_year is not None:
                cand2 = [c for c in cand
                         if vn_year.get(c) is not None and abs(vn_year[c] - bg_year) <= 2]
                if len(cand2) == 1:
                    vid = cand2[0]
                    method = "year_title" if cand_by_title else "year_alias"
                else:
                    method = "ambiguous"
            else:
                method = "ambiguous"

        if vid:
            rows.append({"subject_id": sid, "bg_name": name, "vid": vid, "method": method,
                         "confidence": "high" if method in (
                             "link", "link_corrected", "title", "alias") else "medium",
                         "bg_date_year": bg_year, "vn_year": vn_year.get(vid)})
            stats[method] += 1
        else:
            stats[method or "none"] += 1

    df = pd.DataFrame(rows)
    df.to_csv(out / "bangumi_map.csv", index=False, encoding="utf-8")
    print(f"subjects: {len(subjects)}  mapped: {len(df)} "
          f"({100 * len(df) / max(len(subjects), 1):.1f}%)  distinct vids: {df['vid'].nunique()}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    print("wrote", out / "bangumi_map.csv")


if __name__ == "__main__":
    main()
