#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the per-VN feature table used by the S/E/M axes.

Inputs
------
--vndb      vndb.duckdb  (vn, vn_titles, vn_release_bounds, tag_vn_agg, tag_closure,
             releases, releases_vn, releases_platforms, vn_length_votes, chars,
             chars_vns, chars_traits, traits)
--bangumi   galgame.duckdb  (galgame_subject, galgame_tag)
--map       bangumi_map.csv from build_bangumi_map.py

Output
------
<out>/vn_features.csv   one row per VN: release flags, net-positive tag evidence
                        (f_* indicator + c_* confidence), tag-subtree densities,
                        character/trait aggregates, Bangumi label indicators.

Conventions
-----------
* "tag present" = upvotes > downvotes.  Downvoted applications are not labels
  (G-senjou no Maou's Nukige tag is 2 up / 81 down).
* tag confidence = min(1, upvotes/3) when upvotes > downvotes, else 0.
* release flags only use official, complete, non-patch releases.

Data sources
------------
VNDB dumps      https://vndb.org/d14
Bangumi Archive https://github.com/bangumi/Archive
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

# (tag id, short name) -> f_<short> / c_<short>
TAG_DEFS = [
    ("g214", "nukige"), ("g304", "highsex"), ("g236", "lowsex"), ("g235", "nosex"),
    ("g23", "sexual_content"),
    ("g96", "romance"), ("g104", "comedy"), ("g48", "highschool"), ("g454", "slice"),
    ("g434", "harem"), ("g268", "singleheroine"), ("g743", "manyheroines"),
    ("g1733", "longcommon"), ("g39", "dating"), ("g542", "otome"),
    ("g133", "male_prot"), ("g134", "female_prot"),
    ("g147", "drama"), ("g596", "nakige"), ("g693", "utsuge"), ("g19", "mystery"),
    ("g105", "scifi"), ("g789", "thriller"), ("g2", "fantasy"), ("g7", "horror"),
    ("g12", "action"), ("g148", "multiend"), ("g145", "linear"), ("g606", "branching"),
    ("g2223", "noromance"), ("g709", "kinetic"), ("g598", "episodic"),
    ("g633", "otherpersp"), ("g136", "multiprot"), ("g691", "genreshift"),
    ("g1154", "philosophy"), ("g683", "infodump"), ("g779", "unreliable"),
    ("g32", "adv"), ("g43", "nvl"), ("g330", "gameplay"), ("g21", "othergameplay"),
]

SUBTREE_DEFS = [
    ("g20", "char"), ("g87", "heroine"), ("g385", "heroine_trait"),
    ("g467", "heroine_pers"), ("g1", "theme"), ("g24", "plot"),
    ("g23", "sexual_sub"), ("g147", "drama_sub"), ("g674", "style"),
]

CONSOLE_PLATFORMS = (
    "ps1", "ps2", "ps3", "ps4", "ps5", "psv", "psp", "swi", "sw2", "wii",
    "wiu", "nds", "n3d", "xbo", "xb1", "xb3", "sfc", "sat", "pce", "dc",
    "gba", "gbc", "nes", "msx", "p88", "p98", "x68", "x1s", "fm7", "fm8",
    "fmt", "3do",
)

# Bangumi tag vocabulary -> label family (user-written Chinese tags)
FAM_DEFS = {
    "bg_nukige": {"拔作"},
    "bg_nukige_family": {
        "拔作", "拔", "纯拔", "萌拔", "拔系", "拔作ADV", "鬼畜拔", "拔作岛",
        "剧情拔", "偏拔", "实用拔", "幼女拔作", "甜拔", "短拔", "伪拔作",
        "纯拔作", "拔作(笑)", "这玩意就是拔作", "拔作.画风棒",
    },
    "bg_fei_moe": {"废萌"},
    "bg_moe_family": {"废萌", "萌", "萌作", "萌系", "萌え", "萌えゲー", "萌拔", "萌豚向"},
    "bg_moe_pure": {"废萌", "萌", "萌作", "萌系", "萌え", "萌えゲー"},
    "bg_romance": {"纯爱", "恋爱", "甜作", "扭曲纯爱"},
    "bg_harem": {"后宫"},
    "bg_story_direct": {"剧情", "剧情作", "剧情向", "剧情流", "故事性", "王道剧情",
                        "剧情赞", "神剧情"},
    "bg_story_family": {
        "剧情", "剧情作", "剧情向", "剧情流", "故事性", "王道剧情", "剧情赞", "神剧情",
        "神作", "超神作", "近神作", "氛围作", "氛围", "泣きゲー", "泣", "泣系",
        "泣系之始", "郁", "郁系", "郁作", "致郁", "致郁系", "致郁？", "燃", "燃作",
        "燃系", "燃え", "电波", "毒电波", "狂气", "猎奇", "悬疑", "推理", "科幻",
        "SF", "奇幻", "战斗", "超展开",
    },
    "bg_mystery": {"悬疑", "推理", "侦探"},
    "bg_nakige": {"泣きゲー", "泣", "泣系", "泣系之始"},
    "bg_utsuge": {"致郁", "郁", "郁系", "郁作"},
    "bg_allages": {"全年龄", "全年龄向"},
    "bg_r18": {"R18", "R18gal", "R18G", "ERO-GAL"},
    "bg_horror": {"猎奇", "恐怖"},
    "bg_scifi": {"科幻", "SF"},
}


def tag_sql() -> str:
    parts = []
    for tid, short in TAG_DEFS:
        parts.append(f"max(CASE WHEN tag='{tid}' AND upvotes>downvotes THEN 1 ELSE 0 END) AS f_{short}")
        parts.append(f"max(CASE WHEN tag='{tid}' AND upvotes>downvotes "
                     f"THEN least(1.0, upvotes/3.0) ELSE 0 END) AS c_{short}")
    return ",\n       ".join(parts)


def subtree_sql() -> str:
    parts = []
    for anc, short in SUBTREE_DEFS:
        parts.append(f"count(DISTINCT a.tag) FILTER (WHERE a.upvotes>a.downvotes "
                     f"AND c.ancestor_id='{anc}' AND c.depth>0) AS n_{short}_tags")
    return ",\n       ".join(parts)


def build_vndb_features(con) -> pd.DataFrame:
    tag_df = con.execute(f"SELECT vid, {tag_sql()} FROM tag_vn_agg GROUP BY vid").fetchdf()
    cover_df = con.execute(
        """SELECT vid,
                  count(*) FILTER (WHERE upvotes>downvotes) AS n_tags_pos,
                  count(*) AS n_tag_pairs, sum(votes) AS tag_votes
           FROM tag_vn_agg GROUP BY vid""").fetchdf()
    sub_df = con.execute(
        f"""SELECT a.vid, {subtree_sql()}
            FROM tag_vn_agg a JOIN tag_closure c ON c.tag_id = a.tag
            GROUP BY a.vid""").fetchdf()
    rel_df = con.execute(
        """SELECT rv.vid,
                  count(*) FILTER (WHERE rv.rtype='complete' AND r.official AND NOT r.patch) AS n_rel,
                  min(r.minage) FILTER (WHERE rv.rtype='complete' AND r.official AND NOT r.patch) AS min_minage,
                  max(r.minage) FILTER (WHERE rv.rtype='complete' AND r.official AND NOT r.patch) AS max_minage,
                  bool_or(r.has_ero) FILTER (WHERE rv.rtype='complete' AND r.official AND NOT r.patch) AS any_ero
           FROM releases_vn rv JOIN releases r ON r.id = rv.id GROUP BY rv.vid""").fetchdf()
    cons = "(" + ",".join(f"'{p}'" for p in CONSOLE_PLATFORMS) + ")"
    cons_df = con.execute(
        f"""SELECT DISTINCT rv.vid FROM releases_vn rv
            JOIN releases_platforms rp ON rp.id = rv.id
            WHERE rv.rtype='complete' AND rp.platform IN {cons}""").fetchdf()
    cons_df["has_console"] = 1
    len_df = con.execute(
        "SELECT vid, median(length) AS medlen, count(*) AS n_len_votes "
        "FROM vn_length_votes GROUP BY vid").fetchdf()
    trait_df = con.execute(
        """SELECT cv.vid,
                  count(DISTINCT cv.id) AS n_chars,
                  count(DISTINCT cv.id) FILTER (WHERE coalesce(ch.sex, ch.gender)='f'
                                                AND cv.role IN ('main','primary')) AS n_female_main,
                  count(*) FILTER (WHERE tr.sexual) * 1.0 / nullif(count(*), 0) AS sexual_share
           FROM chars_vns cv
           JOIN chars ch ON ch.id = cv.id
           LEFT JOIN chars_traits ct ON ct.id = cv.id
           LEFT JOIN traits tr ON tr.id = ct.tid
           GROUP BY cv.vid""").fetchdf()
    base_df = con.execute(
        """SELECT v.id AS vid, v.olang, v.c_votecount, v.c_rating, v.devstatus,
                  b.first_release_year, b.first_release_date
           FROM vn v LEFT JOIN vn_release_bounds b ON b.vid = v.id""").fetchdf()

    df = base_df
    for piece in (tag_df, cover_df, sub_df, rel_df, cons_df[["vid", "has_console"]],
                  len_df, trait_df):
        df = df.merge(piece, on="vid", how="left")

    fill0 = [c for c in df.columns if c.startswith(("f_", "c_", "n_", "has_"))]
    df[fill0] = df[fill0].fillna(0)
    df["has_char_data"] = (df["n_chars"] > 0).astype(int)
    df["sexual_share"] = df["sexual_share"].fillna(0.0)
    df["has18"] = (df["max_minage"] == 18).astype("Int64")
    df["has_non18"] = (df["min_minage"] <= 17).astype("Int64")
    df["all_ages"] = (df["min_minage"] == 0).astype("Int64")
    df["rel_unknown"] = (df["n_rel"].fillna(0) == 0).astype(int)
    return df


def build_bangumi_flags(map_df: pd.DataFrame, bgm_db: str, threads: int) -> pd.DataFrame:
    bg = duckdb.connect(str(bgm_db), read_only=True)
    bg.execute(f"SET threads={int(threads)}")
    subj = bg.execute("SELECT id, len(tags) AS n_tags FROM galgame_subject").fetchall()
    tags = bg.execute("SELECT subject_id, tag FROM galgame_tag").fetchall()
    bg.close()

    n_tags = {int(s): int(n or 0) for s, n in subj}
    subj_tags: dict[int, set[str]] = {}
    for sid, tag in tags:
        subj_tags.setdefault(int(sid), set()).add(tag)

    rows = []
    for vid, grp in map_df.groupby("vid"):
        sids = [int(s) for s in grp["subject_id"].tolist()]
        union: set[str] = set()
        max_nt = 0
        for sid in sids:
            union |= subj_tags.get(sid, set())
            max_nt = max(max_nt, n_tags.get(sid, 0))
        row = {"vid": vid, "bg_matched": 1, "bg_n_tags": max_nt,
               "bg_truncated": int(max_nt >= 11), "bg_n_subjects": len(sids)}
        for col, defs in FAM_DEFS.items():
            row[col] = int(bool(union & defs))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vndb", required=True, help="vndb.duckdb")
    ap.add_argument("--bangumi", required=True, help="galgame.duckdb")
    ap.add_argument("--map", default=None, help="bangumi_map.csv (default: <out>/bangumi_map.csv)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    map_path = Path(args.map) if args.map else out / "bangumi_map.csv"

    map_df = pd.read_csv(map_path)
    con = duckdb.connect(str(args.vndb), read_only=True)
    con.execute(f"SET threads={int(args.threads)}")
    feats = build_vndb_features(con)
    con.close()

    bgf = build_bangumi_flags(map_df, args.bangumi, args.threads)
    feats = feats.merge(bgf, on="vid", how="left")
    for c in [c for c in feats.columns if c.startswith("bg_")]:
        feats[c] = feats[c].fillna(0).astype(int)

    feats.to_csv(out / "vn_features.csv", index=False, encoding="utf-8")
    print(f"vn_features: {feats.shape} -> {out / 'vn_features.csv'}")
    print(f"bg matched VNs: {int(feats['bg_matched'].sum())}"
          f" | nukige: {int(feats['bg_nukige'].sum())}"
          f" | fei_moe: {int(feats['bg_fei_moe'].sum())}"
          f" | story_family: {int(feats['bg_story_family'].sum())}"
          f" | allages: {int(feats['bg_allages'].sum())}")
    print(f"tag coverage: median n_tags_pos = {feats['n_tags_pos'].median()}"
          f" | VNs with >=10: {int((feats['n_tags_pos'] >= 10).sum())}")


if __name__ == "__main__":
    main()
