#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build (or rebuild) ``bangumi/galgame.duckdb`` from the Bangumi wiki archive.

Source: ``bangumi/dump-*/subject.jsonlines`` (one JSON object per line).
Selection: ``type == 4`` (游戏) **and** the ``meta_tags`` array contains the
public meta tag ``Galgame``.

Output database contains:
    galgame_subject  -- one row per matching subject: id, name, tags
    galgame_tag      -- view: subject id/name x tag name/count (unnested)
    _bangumi_meta    -- source dump, filter mode, row counts, build time

Alongside the database it (re)writes ``bangumi/galgame_tags.md`` -- a human
readable list of *every* tag that occurs in the selection, with counts.

The database is built into a temporary file and atomically swapped in only
after a successful build, so an interrupted rebuild never corrupts the
existing file.

Usage
-----
    python bangumi/build_galgame_duckdb.py
    python bangumi/build_galgame_duckdb.py --dump-dir bangumi/dump-2026-11-03.210402Z
    python bangumi/build_galgame_duckdb.py --include-lowercase     # 同时匹配小写 galgame

Re-run the same command after dropping a newer ``dump-*`` directory under
``bangumi/``; the newest dump is picked automatically.

Requires: ``python -m pip install duckdb``
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import os
import sys
import time

import duckdb

BANGUMI_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(BANGUMI_DIR, "galgame.duckdb")
DEFAULT_TAG_MD = os.path.join(BANGUMI_DIR, "galgame_tags.md")
SOURCE_NAME = "subject.jsonlines"
DEFAULT_META_TAG = "Galgame"

# Columns extracted from subject.jsonlines.  Only these are parsed; the huge
# summary string is never materialized (infobox is, to extract the VNDB link).
JSON_COLUMNS = {
    "id": "BIGINT",
    "type": "INTEGER",
    "name": "VARCHAR",
    "infobox": "VARCHAR",
    "tags": "JSON",
    "meta_tags": "JSON",
}

# The infobox is Bangumi wiki syntax; VNDB links look like
#   |链接={ ... [VNDB|https://vndb.org/v4] ... }
#   |VNDB= https://vndb.org/v20275
#   |website= https://vndb.org/v14234/chars#chars
# so the first vndb.org/<kind><number> path segment is taken.  The 12 "r..."
# (release) links that occur are kept as-is; rows without a link stay NULL.
VNDB_PATTERN = r"(?i)https?://(?:www\.)?vndb\.org/([a-z][0-9]+)"

DDL_TABLE = """
CREATE TABLE galgame_subject (
    id       BIGINT PRIMARY KEY,
    name     VARCHAR NOT NULL,
    tags     STRUCT(name VARCHAR, count BIGINT)[],
    vndb_id  VARCHAR,   -- e.g. 'v1234' / 'r567'; NULL when the infobox has no VNDB link
    vndb_url VARCHAR    -- 'https://vndb.org/v1234'; NULL when the infobox has no VNDB link
);
"""

DDL_META = """
CREATE TABLE _bangumi_meta (
    key   VARCHAR PRIMARY KEY,
    value VARCHAR
);
"""

# One row per (subject, tag); convenient for tag-frequency analysis.
SQL_VIEW_TAG = """
CREATE VIEW galgame_tag AS
SELECT s.id          AS subject_id,
       s.name        AS subject_name,
       u.tag.name    AS tag,
       u.tag.count   AS tag_count
FROM galgame_subject s,
     UNNEST(s.tags) AS u(tag);
"""


def sql_str(value: str) -> str:
    """Quote a Python string as a DuckDB SQL literal."""
    return "'" + value.replace("'", "''") + "'"


def sql_path(path: str) -> str:
    return sql_str(os.path.abspath(path).replace("\\", "/"))


def md_cell(tag: str) -> str:
    """Render a tag as a monospace markdown table cell, safely."""
    cell = tag.replace("|", "\\|")          # must escape before the table is parsed
    if "`" in tag:                          # code span cannot contain a backtick
        return f"<code>{cell}</code>"
    return f"`{cell}`"


def write_tag_md(con, md_path: str, read_json: str, tag_cond: str,
                 meta: dict[str, str]) -> int:
    """Write ``galgame_tags.md``: every tag that occurs, with counts.

    Two sections: the ``tags`` field of the selected subjects (the main list),
    and an appendix with the source ``meta_tags`` values that occur on those
    subjects (those are not stored in the database, so they are re-read from
    the dump here).  Returns ``(distinct_tag_count, temp_md_path)`` so the
    caller can swap it into place atomically after the database is ready.
    """
    tags = con.execute("""
        SELECT tag,
               count(*)          AS subjects,
               sum(tag_count)    AS votes
        FROM galgame_tag
        GROUP BY tag
        ORDER BY subjects DESC, votes DESC, tag
    """).fetchall()
    meta_tags = con.execute(f"""
        SELECT mt, count(*) AS n
        FROM (
            SELECT unnest(CAST(meta_tags AS VARCHAR[])) AS mt
            FROM {read_json}
            WHERE type = 4 AND ({tag_cond})
        )
        GROUP BY mt
        ORDER BY n DESC, mt
    """).fetchall()
    total = con.execute("SELECT count(*) FROM galgame_subject").fetchone()[0]

    lines: list[str] = []
    w = lines.append
    w("# Bangumi Galgame 子库：全部 tag 列表")
    w("")
    w("> 本文件由 `bangumi/build_galgame_duckdb.py` 自动生成，**请勿手改**；重建子库时自动更新。")
    w("")
    w(f"- 数据来源：`{meta['source_dump']}/{meta['source_file']}`（{meta['source_mtime']}）")
    w(f"- 筛选口径：`type = 4`（游戏）且 `meta_tags` 包含 {meta['filter_meta_tag']}"
      f"（{meta['filter_match_mode']}）")
    w(f"- 条目数：**{total:,}**；tag 记录数：**{int(meta['tag_pairs'].replace(',', '')):,}**；"
      f"不同 tag：**{len(tags):,}**")
    w(f"- 排序：覆盖条目数 ↓，计数合计 ↓，tag 名称 ↑")
    w("- 说明：上游 `tags` 只导出**部分**标签（每条最多 11 个），因此这不是 Bangumi 的全量标签；"
      "`计数合计` 是该 tag 在 Bangumi 上的用户打标次数之和。")
    w("")
    w("## 1. 全部 tag（`galgame_subject.tags`）")
    w("")
    w("| # | tag | 覆盖条目数 | 计数合计 | 覆盖比例 |")
    w("| ---: | --- | ---: | ---: | ---: |")
    for i, (tag, subjects, votes) in enumerate(tags, 1):
        share = subjects * 100.0 / total if total else 0.0
        w(f"| {i} | {md_cell(tag)} | {subjects} | {votes} | {share:.2f}% |")
    w("")
    w(f"## 2. 附：`meta_tags` 中出现过的公共标签（{len(meta_tags)} 个）")
    w("")
    w("> 这些是源文件 `meta_tags`（公共标签，2025-04 起导出）在该子集上出现过的取值；"
      "它们**没有**存进 `galgame.duckdb`，此处仅供对照。")
    w("")
    w("| # | meta_tag | 覆盖条目数 |")
    w("| ---: | --- | ---: |")
    for i, (mt, n) in enumerate(meta_tags, 1):
        w(f"| {i} | {md_cell(mt)} | {n} |")
    w("")

    tmp_path = md_path + ".building"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return len(tags), tmp_path


def find_dump_dir(explicit: str | None) -> str:
    """Locate the dump directory (newest ``dump-*`` unless --dump-dir given)."""
    if explicit:
        dump = os.path.abspath(explicit)
    else:
        candidates = sorted(
            p for p in glob.glob(os.path.join(BANGUMI_DIR, "dump-*"))
            if os.path.isfile(os.path.join(p, SOURCE_NAME))
        )
        if not candidates:
            raise SystemExit(
                f"error: no dump-* directory containing {SOURCE_NAME} found under "
                f"{BANGUMI_DIR!r}; pass --dump-dir explicitly."
            )
        dump = candidates[-1]  # names are dump-YYYY-MM-DD.HHMMSSZ -> sorts by time

    source = os.path.join(dump, SOURCE_NAME)
    if not os.path.isfile(source):
        raise SystemExit(f"error: {source!r} not found")
    return dump


def build(dump_dir: str, db_path: str, meta_tag: str, include_lowercase: bool,
          threads: int, memory_limit: str | None,
          tag_md: str | None = None) -> None:
    t_start = time.time()
    source = os.path.join(dump_dir, SOURCE_NAME)
    src_size = os.path.getsize(source)
    src_mtime = _dt.datetime.fromtimestamp(
        os.path.getmtime(source)).astimezone().isoformat(timespec="seconds")

    # Candidate literal meta_tag values.  The archive contains both the
    # canonical "Galgame" and a lowercase "galgame" variant; --include-lowercase
    # matches them together (without lambdas, so the script also works on
    # older DuckDB versions).
    candidates = [meta_tag]
    if include_lowercase:
        for variant in (meta_tag.lower(), meta_tag.upper(), meta_tag.title()):
            if variant not in candidates:
                candidates.append(variant)
    match_mode = "case-insensitive" if include_lowercase else "exact"
    tag_cond = " OR ".join(
        f"list_contains(CAST(meta_tags AS VARCHAR[]), {sql_str(v)})" for v in candidates
    )

    columns_spec = "{" + ", ".join(f"{sql_str(k)}: {sql_str(v)}" for k, v in JSON_COLUMNS.items()) + "}"
    read_json = (
        f"read_json({sql_path(source)}, format = 'newline_delimited', "
        f"columns = {columns_spec})"
    )

    tmp_path = db_path + ".building"
    for p in (tmp_path, tmp_path + ".wal"):
        if os.path.exists(p):
            os.remove(p)

    log = lambda msg: print(msg, flush=True)
    log(f"source dump : {os.path.abspath(dump_dir)}")
    log(f"  file      : {SOURCE_NAME} ({src_size:,} bytes, mtime {src_mtime})")
    log(f"target db   : {os.path.abspath(db_path)}")
    log(f"filter      : type = 4 (游戏) AND meta_tags 包含 {candidates} ({match_mode})")

    con = duckdb.connect(tmp_path)
    try:
        con.execute(f"SET threads = {int(threads)}")
        if memory_limit:
            con.execute(f"SET memory_limit = {sql_str(memory_limit)}")
        con.execute("SET preserve_insertion_order = false")

        t0 = time.time()
        con.execute(DDL_TABLE)
        con.execute(f"""
            INSERT INTO galgame_subject (id, name, tags, vndb_id, vndb_url)
            SELECT
                id,
                name,
                tags_typed,
                vndb_id,
                CASE WHEN vndb_id IS NULL THEN NULL
                     ELSE 'https://vndb.org/' || vndb_id END
            FROM (
                SELECT
                    id,
                    name,
                    CAST(tags AS STRUCT(name VARCHAR, count BIGINT)[]) AS tags_typed,
                    NULLIF(lower(TRIM(regexp_extract(
                        COALESCE(infobox, ''), {sql_str(VNDB_PATTERN)}, 1))), '') AS vndb_id
                FROM {read_json}
                WHERE type = 4
                  AND ({tag_cond})
                ORDER BY id
            )
        """)
        rows = con.execute("SELECT count(*) FROM galgame_subject").fetchone()[0]
        log(f"scanned + loaded {rows:,} subjects in {time.time() - t0:.1f}s")

        if rows == 0:
            raise SystemExit("error: the filter matched 0 subjects; refusing to "
                             "replace the target database")

        # -------- integrity checks --------
        distinct_ids = con.execute(
            "SELECT count(DISTINCT id) FROM galgame_subject").fetchone()[0]
        if distinct_ids != rows:
            raise SystemExit(f"error: duplicate ids ({rows} rows, "
                             f"{distinct_ids} distinct)")
        nulls = con.execute("""
            SELECT count(*) FILTER (WHERE name IS NULL),
                   count(*) FILTER (WHERE tags IS NULL)
            FROM galgame_subject
        """).fetchone()
        if any(nulls):
            raise SystemExit(f"error: unexpected NULL name/tags: {nulls}")

        # vndb_id / vndb_url must be either both NULL or both set, and the id
        # must look like a VNDB id; the URL must be the canonical form.
        bad_vndb = con.execute(f"""
            SELECT count(*) FROM galgame_subject
            WHERE (vndb_id IS NULL) <> (vndb_url IS NULL)
               OR (vndb_id IS NOT NULL AND NOT regexp_matches(vndb_id, '^[a-z][0-9]+$'))
               OR (vndb_url IS NOT NULL AND vndb_url <> 'https://vndb.org/' || vndb_id)
        """).fetchone()[0]
        if bad_vndb:
            raise SystemExit(f"error: {bad_vndb} rows with malformed vndb_id/vndb_url")

        # -------- convenience view + metadata --------
        con.execute(DDL_META)
        con.execute(SQL_VIEW_TAG)

        tag_pairs = con.execute("SELECT count(*) FROM galgame_tag").fetchone()[0]
        subjects_with_tags = con.execute(
            "SELECT count(*) FILTER (WHERE len(tags) > 0) FROM galgame_subject").fetchone()[0]
        with_vndb, vndb_v, vndb_r = con.execute("""
            SELECT count(*) FILTER (WHERE vndb_id IS NOT NULL),
                   count(*) FILTER (WHERE vndb_id LIKE 'v%'),
                   count(*) FILTER (WHERE vndb_id LIKE 'r%')
            FROM galgame_subject
        """).fetchone()

        meta = {
            "source_dump": os.path.basename(os.path.abspath(dump_dir)),
            "source_file": os.path.basename(source),
            "source_size_bytes": f"{src_size:,}",
            "source_mtime": src_mtime,
            "filter_type": "4 (游戏)",
            "filter_meta_tag": ", ".join(candidates),
            "filter_match_mode": match_mode,
            "filter_sql": f"type = 4 AND ({tag_cond})",
            "row_count": f"{rows:,}",
            "tag_pairs": f"{tag_pairs:,}",
            "subjects_with_tags": f"{subjects_with_tags:,}",
            "subjects_without_tags": f"{rows - subjects_with_tags:,}",
            "subjects_with_vndb_link": f"{with_vndb:,}",
            "subjects_without_vndb_link": f"{rows - with_vndb:,}",
            "vndb_link_prefixes": f"v={vndb_v:,}, r={vndb_r:,}",
            "vndb_link_extraction": f"infobox 中第一个 vndb.org/<id>（正则 {VNDB_PATTERN}）；"
                                    f"无链接时为 NULL",
            "built_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "built_by": "bangumi/build_galgame_duckdb.py",
            "duckdb_version": duckdb.__version__,
            "python_version": sys.version.split()[0],
        }
        con.executemany("INSERT INTO _bangumi_meta VALUES (?, ?)", list(meta.items()))

        # -------- companion tag list (markdown) --------
        md_info = None
        if tag_md:
            n_tags, md_tmp = write_tag_md(con, tag_md, read_json, tag_cond, meta)
            md_info = (tag_md, md_tmp, n_tags)

        con.execute("CHECKPOINT")
    finally:
        con.close()

    # -------- atomic swap (database, then its companion tag list) --------
    size = os.path.getsize(tmp_path)
    if os.path.exists(db_path):
        os.remove(db_path)  # Windows: os.replace over an existing file can fail
    wal = db_path + ".wal"
    if os.path.exists(wal):
        os.remove(wal)
    os.replace(tmp_path, db_path)

    if md_info:
        md_path, md_tmp, n_tags = md_info
        md_size = os.path.getsize(md_tmp)
        if os.path.exists(md_path):
            os.remove(md_path)
        os.replace(md_tmp, md_path)
    else:
        n_tags = md_size = 0

    log("")
    log(f"subjects    : {rows:,}")
    log(f"tag pairs   : {tag_pairs:,}")
    log(f"output      : {os.path.abspath(db_path)} ({size / 1e6:,.2f} MB)")
    if md_info:
        log(f"tag list md : {os.path.abspath(md_path)} "
            f"({n_tags:,} tags, {md_size / 1e6:,.2f} MB)")
    log(f"elapsed     : {time.time() - t_start:,.1f}s")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build bangumi/galgame.duckdb from a Bangumi wiki dump.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--dump-dir", default=None,
                    help="dump directory (default: newest bangumi/dump-*)")
    ap.add_argument("--db", default=DEFAULT_DB,
                    help="output DuckDB file")
    ap.add_argument("--meta-tag", default=DEFAULT_META_TAG,
                    help="meta_tags value to select on")
    ap.add_argument("--include-lowercase", action="store_true",
                    help="also match case variants of --meta-tag (archive has both "
                         "'Galgame' and 'galgame')")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4,
                    help="DuckDB thread count")
    ap.add_argument("--memory-limit", default=None,
                    help="DuckDB memory limit, e.g. '2GB'")
    ap.add_argument("--tag-md", default=DEFAULT_TAG_MD,
                    help="companion markdown listing every tag that occurs")
    ap.add_argument("--no-tag-md", action="store_true",
                    help="do not write the companion tag markdown")
    args = ap.parse_args(argv)

    dump_dir = find_dump_dir(args.dump_dir)
    build(dump_dir, os.path.abspath(args.db), args.meta_tag,
          args.include_lowercase, args.threads, args.memory_limit,
          None if args.no_tag_md else os.path.abspath(args.tag_md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
