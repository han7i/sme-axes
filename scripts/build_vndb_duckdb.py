#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_vndb_duckdb.py -- Build (or rebuild) a DuckDB database from a VNDB
database dump directory (the ``vndb-db-YYYY-MM-DD`` export).

What it does
------------
1. Locates the dump directory (``vndb-db-*/`` containing ``db/`` and
   ``schema_plain.sql``), unless ``--dump-dir`` is given.
2. Parses ``schema_plain.sql`` to obtain, for every table, the column order,
   PostgreSQL types, NOT NULL flags and primary keys.  ``db/<table>.header``
   is treated as the authoritative description of the *data file* layout and
   is cross-checked against the schema.
3. Reads every ``db/<table>`` file (PostgreSQL ``COPY ... TO`` text format:
   TAB separated, ``\\N`` = NULL, backslash escapes) into a typed table.
4. Creates a set of analysis views that are geared towards *temporal*
   questions about VNDB tags and traits (see ``VIEWS`` below).
5. Stores dump/build metadata in ``_vndb_meta`` and per-table row counts in
   ``_vndb_rowcounts``.
6. Writes everything into a temporary database file and atomically replaces
   the target ``.duckdb`` file only after a successful build, so an interrupted
   rebuild never leaves a half-written database behind.

Usage
-----
    python build_vndb_duckdb.py
    python build_vndb_duckdb.py --dump-dir vndb-db-2026-11-04 --db vndb.duckdb

Re-run the very same command after dropping a newer dump into the workspace;
the newest ``vndb-db-*`` directory is picked up automatically.

Requirements
------------
    pip install duckdb

The script needs ~2 GB of free RAM and 1-2 GB of free disk space for the
current dump size.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import glob
import os
import re
import sys
import time
import traceback

try:
    import duckdb
except ImportError:  # pragma: no cover
    sys.stderr.write(
        "error: the 'duckdb' Python package is required.\n"
        "       install it with:  python -m pip install duckdb\n"
    )
    raise SystemExit(2)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DEFAULT_DB_NAME = "vndb.duckdb"
DUMP_GLOB = "vndb-db-*"

# PostgreSQL type name -> DuckDB type name.  Anything not listed (enums, custom
# domains, ...) is stored as VARCHAR, which is lossless for this dump.
PG_TYPE_MAP = {
    "integer": "INTEGER",
    "smallint": "SMALLINT",
    "bigint": "BIGINT",
    "text": "VARCHAR",
    "boolean": "BOOLEAN",
    "date": "DATE",
    "numeric": "DECIMAL",
    "animation": "SMALLINT",   # domain over smallint
}

# PostgreSQL control characters are never emitted raw by COPY, but be explicit
# about the escape sequences that COPY *does* emit (see PostgreSQL docs,
# "Text Format").  We undo them in this order:
#   1. '\\\\'  -> sentinel (so that a literal backslash is protected)
#   2. '\\n' '\\t' '\\r' '\\b' '\\f' '\\v' -> the actual control character
#   3. sentinel -> '\\'
# The sentinel is chr(1); the VNDB dump contains no raw control characters, so
# it cannot collide with real data (verified for the 2026-11-04 dump).
_BACKSLASH = "chr(92)"
_SENTINEL = "chr(1)"


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(msg, flush=True)


def quote_ident(name: str) -> str:
    """Quote a SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def sql_str(value: str) -> str:
    """Quote a Python string as a DuckDB SQL string literal (backslashes are
    literal in DuckDB string literals, so only single quotes need doubling)."""
    return "'" + value.replace("'", "''") + "'"


def unescape_sql(expr: str) -> str:
    """SQL expression undoing PostgreSQL COPY text-format escaping."""
    out = f"replace({expr}, ({_BACKSLASH}||{_BACKSLASH}), {_SENTINEL})"
    for letter, code in (("n", 10), ("t", 9), ("r", 13), ("b", 8), ("f", 12), ("v", 11)):
        out = f"replace({out}, ({_BACKSLASH}||'{letter}'), chr({code}))"
    out = f"replace({out}, {_SENTINEL}, {_BACKSLASH})"
    return out


def array_sql(expr: str, duck_type: str, needs_unescape: bool) -> str:
    """Convert a PostgreSQL array literal ('{1,2,3}' / '{}') to a DuckDB list.

    PostgreSQL array output always starts with '{' and ends with '}', so
    stripping exactly one character at each end is safe.  This fast path is
    only used for *numeric* arrays, whose elements can never contain quotes,
    commas or escape sequences; text/enum/uuid arrays are handled by the
    ``pg_array_to_list`` UDF below, because DuckDB's VARCHAR -> LIST cast
    cannot represent elements containing an apostrophe.
    """
    inner = unescape_sql(expr) if needs_unescape else expr
    return (
        f"CAST('[' || substr({inner}, 2, length({inner}) - 2) || ']' "
        f"AS {duck_type}[])"
    )


def parse_pg_array(raw: str | None):
    """Parse a PostgreSQL ``array_out`` literal into a Python list of strings.

    Handles: unquoted elements, double-quoted elements (the only quoted form
    PostgreSQL emits), backslash escapes inside quoted elements, the unquoted
    ``NULL`` element, empty arrays ('{}') and NULL.
    """
    if raw is None:
        return None
    if len(raw) < 2 or raw[0] != "{" or raw[-1] != "}":
        raise ValueError(f"not a PostgreSQL array literal: {raw[:80]!r}")
    body = raw[1:-1]
    if body == "":
        return []

    out: list[str | None] = []
    i, n = 0, len(body)
    while i < n:
        if body[i] == '"':
            i += 1
            buf: list[str] = []
            while i < n:
                ch = body[i]
                if ch == "\\":           # escaped character inside an element
                    i += 1
                    if i < n:
                        buf.append(body[i])
                        i += 1
                elif ch == '"':
                    i += 1
                    if i < n and body[i] == '"':   # tolerate doubled quotes
                        buf.append('"')
                        i += 1
                    else:
                        break
                else:
                    buf.append(ch)
                    i += 1
            out.append("".join(buf))
        else:
            j = i
            while j < n and body[j] != ",":
                j += 1
            token = body[i:j]
            out.append(None if token == "NULL" else token)
            i = j
        if i < n and body[i] == ",":
            i += 1
    return out


# --------------------------------------------------------------------------- #
# Schema parsing (schema_plain.sql)
# --------------------------------------------------------------------------- #

class Column:
    __slots__ = ("name", "pg_type", "is_array", "base", "nullable")

    def __init__(self, name: str, pg_type: str):
        self.name = name
        self.pg_type = pg_type
        is_array = pg_type.endswith("[]")
        self.is_array = is_array
        self.base = pg_type[:-2] if is_array else pg_type
        self.nullable = True

    @property
    def duck_base(self) -> str:
        return PG_TYPE_MAP.get(self.base, "VARCHAR")

    @property
    def duck_type(self) -> str:
        return self.duck_base + ("[]" if self.is_array else "")

    @property
    def needs_unescape(self) -> bool:
        # integer/smallint lists never contain escape sequences
        return self.duck_base == "VARCHAR"


class Table:
    __slots__ = ("name", "columns", "primary_key")

    def __init__(self, name: str):
        self.name = name
        self.columns: list[Column] = []
        self.primary_key: list[str] = []

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name}: no column {name!r}")


def _split_top_level(body: str) -> list[str]:
    """Split a CREATE TABLE body on commas that are not inside parentheses."""
    parts, depth, buf = [], 0, []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if "".join(buf).strip():
        parts.append("".join(buf))
    return parts


def parse_schema(schema_path: str) -> dict[str, Table]:
    """Parse ``schema_plain.sql`` into an ordered mapping of Table objects."""
    text = open(schema_path, "r", encoding="utf-8").read()
    tables: dict[str, Table] = {}

    for match in re.finditer(r"CREATE\s+TABLE\s+(\w+)\s*\(", text, re.IGNORECASE):
        name = match.group(1)
        start = match.end()  # position just after '('
        depth, i = 1, start
        while i < len(text) and depth:
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
            i += 1
        body = text[start:i - 1]

        table = Table(name)
        for raw in _split_top_level(body):
            piece = raw.strip()
            if not piece:
                continue
            pk = re.match(r"PRIMARY\s+KEY\s*\(([^)]*)\)", piece, re.IGNORECASE)
            if pk:
                table.primary_key = [c.strip() for c in pk.group(1).split(",")]
                continue
            m = re.match(r"(\w+)\s+(.+)$", piece, re.DOTALL)
            if not m:
                raise ValueError(f"cannot parse column definition: {piece!r}")
            col_name, rest = m.group(1), m.group(2).strip()
            # strip trailing constraints/checks/defaults to isolate the type
            rest = re.split(r"\s+(?:NOT\s+NULL|NULL|DEFAULT|CHECK|UNIQUE|REFERENCES)\b",
                            rest, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            m2 = re.match(r"([A-Za-z_]\w*)(\[\])?", rest)
            if not m2:
                raise ValueError(f"cannot parse type of {name}.{col_name}: {rest!r}")
            pg_type = m2.group(1) + (m2.group(2) or "")
            col = Column(col_name, pg_type)
            col.nullable = not re.search(r"\bNOT\s+NULL\b", piece, re.IGNORECASE)
            table.columns.append(col)

        # PRIMARY KEY columns are implicitly NOT NULL (the PK clause is parsed
        # after the columns, so this has to be a second pass).
        for pk_col in table.primary_key:
            for col in table.columns:
                if col.name == pk_col:
                    col.nullable = False
                    break

        tables[name] = table
    return tables


def read_data_header(dump_dir: str, table: str) -> list[str]:
    path = os.path.join(dump_dir, "db", table + ".header")
    with open(path, "r", encoding="utf-8") as fh:
        names = fh.read().rstrip("\r\n").split("\t")
    return [n for n in names]


# --------------------------------------------------------------------------- #
# Dump directory discovery
# --------------------------------------------------------------------------- #

def find_dump_dir(explicit: str | None) -> str:
    if explicit:
        dump = os.path.abspath(explicit)
    else:
        candidates = sorted(
            p for p in glob.glob(os.path.join(os.getcwd(), DUMP_GLOB))
            if os.path.isdir(os.path.join(p, "db"))
            and os.path.isfile(os.path.join(p, "schema_plain.sql"))
        )
        if not candidates:
            raise SystemExit(
                f"error: no '{DUMP_GLOB}' dump directory found in {os.getcwd()!r}.\n"
                f"       pass --dump-dir explicitly."
            )
        dump = os.path.abspath(candidates[-1])

    for required in ("db", "schema_plain.sql", "import.sql"):
        if not os.path.exists(os.path.join(dump, required)):
            raise SystemExit(f"error: {dump!r} is not a VNDB dump: missing {required!r}")
    return dump


def read_timestamp(dump_dir: str) -> str | None:
    path = os.path.join(dump_dir, "TIMESTAMP")
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read().strip() or None


# --------------------------------------------------------------------------- #
# Table loading
# --------------------------------------------------------------------------- #

def create_table_sql(table: Table) -> str:
    lines = []
    for col in table.columns:
        lines.append(
            f"  {quote_ident(col.name)} {col.duck_type}"
            + ("" if col.nullable else " NOT NULL")
        )
    if table.primary_key:
        cols = ", ".join(quote_ident(c) for c in table.primary_key)
        lines.append(f"  PRIMARY KEY ({cols})")
    body = ",\n".join(lines)
    return f"CREATE TABLE {quote_ident(table.name)} (\n{body}\n);"


def select_exprs(table: Table) -> tuple[list[str], list[str]]:
    """Return (column list, select expressions) for the INSERT statement.

    Expressions read from the raw VARCHAR columns produced by read_csv().
    """
    cols, exprs = [], []
    for col in table.columns:
        src = quote_ident(col.name)
        if col.is_array:
            if col.needs_unescape:
                # text / enum / uuid arrays: parse in Python (see parse_pg_array)
                expr = f"pg_array_to_list({unescape_sql(src)})"
            else:
                expr = array_sql(src, col.duck_base, False)
        elif col.duck_base == "VARCHAR":
            expr = unescape_sql(src)
        else:
            expr = f"CAST({src} AS {col.duck_type})"
        cols.append(quote_ident(col.name))
        exprs.append(f"{expr} AS {src}")
    return cols, exprs


def load_table(con, table: Table, dump_dir: str, header: list[str]) -> int:
    data_path = os.path.join(dump_dir, "db", table.name).replace("\\", "/")

    # Validate that schema and data layout agree (set-wise: read_csv maps by
    # position, and we then rename by the .header order).
    schema_names = [c.name for c in table.columns]
    if sorted(header) != sorted(schema_names) or len(header) != len(schema_names):
        missing = [c for c in schema_names if c not in header]
        extra = [c for c in header if c not in schema_names]
        raise SystemExit(
            f"error: {table.name}: data header and schema disagree.\n"
            f"       missing in data : {missing}\n"
            f"       extra in data   : {extra}"
        )

    # The .header describes the physical column order of the data file; build a
    # read_csv column spec in that order.
    type_by_name = {c.name: c for c in table.columns}
    spec = ", ".join(f"{sql_str(name)}: 'VARCHAR'" for name in header)

    cols, exprs = select_exprs(table)
    # Reorder the source columns to the .header order so that positional
    # mapping in read_csv is correct, while the INSERT names every column
    # explicitly.
    read_csv = (
        f"read_csv({sql_str(data_path)}, header=false, sep='\\t', quote='', "
        f"escape='', nullstr='\\N', columns={{{spec}}})"
    )
    sql = (
        f"INSERT INTO {quote_ident(table.name)} ({', '.join(cols)})\n"
        f"SELECT {', '.join(exprs)}\nFROM {read_csv};"
    )
    con.execute(sql)
    return con.execute(f"SELECT count(*) FROM {quote_ident(table.name)}").fetchone()[0]


# --------------------------------------------------------------------------- #
# Analysis views (focused on tag / trait time relationships)
# --------------------------------------------------------------------------- #

VIEWS: list[tuple[str, str]] = [
    # ---- id/type helpers --------------------------------------------------- #
    ("entry_meta_typed", """
        SELECT
            id,
            substr(id, 1, 1)                        AS kind,
            TRY_CAST(substr(id, 2) AS BIGINT)       AS num,
            created,
            lastmod,
            revision,
            num_edits,
            num_users,
            datediff('day', created, lastmod)       AS days_created_to_lastmod
        FROM entry_meta
    """),

    # ---- hierarchy closures ------------------------------------------------ #
    ("tag_closure", """
        WITH RECURSIVE walk(root_id, node_id, depth) AS (
            SELECT id, id, 0 FROM tags
            UNION ALL
            SELECT w.root_id, p.parent, w.depth + 1
            FROM walk w
            JOIN tags_parents p ON p.id = w.node_id
            WHERE w.depth < 32
        )
        SELECT DISTINCT root_id AS tag_id, node_id AS ancestor_id, depth
        FROM walk
    """),
    ("trait_closure", """
        WITH RECURSIVE walk(root_id, node_id, depth) AS (
            SELECT id, id, 0 FROM traits
            UNION ALL
            SELECT w.root_id, p.parent, w.depth + 1
            FROM walk w
            JOIN traits_parents p ON p.id = w.node_id
            WHERE w.depth < 32
        )
        SELECT DISTINCT root_id AS trait_id, node_id AS ancestor_id, depth
        FROM walk
    """),

    # ---- VN release dates (the "time" anchor for VN-side analysis) --------- #
    ("vn_release_dates", """
        WITH base AS (
            SELECT
                r.id                                   AS rid,
                rv.vid,
                rv.rtype,
                r.released,
                CAST(r.released // 10000 AS INTEGER)       AS year_raw,
                CAST((r.released // 100) % 100 AS INTEGER) AS month_raw,
                CAST(r.released % 100 AS INTEGER)          AS day_raw,
                r.official,
                r.minage,
                r.has_ero
            FROM releases r
            JOIN releases_vn rv ON rv.id = r.id
        ),
        d AS (
            SELECT *,
                CASE
                    WHEN released = 99999999 THEN 'unknown'
                    WHEN month_raw = 99       THEN 'year'
                    WHEN day_raw = 99         THEN 'month'
                    ELSE 'day'
                END AS precision
            FROM base
        )
        SELECT
            rid,
            vid,
            rtype,
            released,
            precision,
            CASE WHEN precision <> 'unknown' THEN year_raw END      AS released_year,
            CASE WHEN month_raw BETWEEN 1 AND 12 THEN month_raw END  AS released_month,
            CASE WHEN day_raw BETWEEN 1 AND 31 THEN day_raw END      AS released_day,
            CASE WHEN precision <> 'unknown'
                 THEN make_date(year_raw,
                                CASE WHEN month_raw BETWEEN 1 AND 12 THEN month_raw ELSE 1 END,
                                CASE WHEN day_raw   BETWEEN 1 AND 31 THEN day_raw   ELSE 1 END)
            END                                                     AS released_date,
            CASE WHEN precision = 'day' THEN make_date(year_raw, month_raw, day_raw) END
                                                                    AS released_date_exact,
            official,
            minage,
            has_ero
        FROM d
    """),
    ("vn_release_bounds", """
        SELECT
            vid,
            count(*)                                                  AS n_releases,
            count(*) FILTER (WHERE precision = 'day')                 AS n_releases_exact,
            min(released_date_exact)                                  AS first_release_date,
            max(released_date_exact)                                  AS last_release_date,
            min(released_year)                                        AS first_release_year,
            max(released_year)                                        AS last_release_year,
            min(released) FILTER (WHERE precision <> 'unknown')       AS first_released_int
        FROM vn_release_dates
        GROUP BY vid
    """),

    # ---- tag usage over time ----------------------------------------------- #
    ("tag_vn_agg", """
        SELECT
            tag,
            vid,
            count(*)                                   AS votes,
            count(*) FILTER (WHERE NOT ignore)         AS effective_votes,
            count(*) FILTER (WHERE vote > 0)           AS upvotes,
            count(*) FILTER (WHERE vote < 0)           AS downvotes,
            avg(vote)                                  AS avg_vote,
            max(vote)                                  AS max_vote,
            min(date)                                  AS first_vote_date,
            max(date)                                  AS last_vote_date,
            max(spoiler) FILTER (WHERE spoiler IS NOT NULL) AS max_spoiler,
            bool_or(ignore)                            AS any_ignored
        FROM tags_vn
        GROUP BY tag, vid
    """),
    ("tag_vn_timeline", """
        SELECT
            a.tag,
            a.vid,
            t.name                                     AS tag_name,
            t.cat                                      AS tag_category,
            em.created                                 AS tag_created,
            em.lastmod                                 AS tag_lastmod,
            a.votes,
            a.effective_votes,
            a.upvotes,
            a.downvotes,
            a.avg_vote,
            a.first_vote_date,
            a.last_vote_date,
            b.first_release_date                       AS vn_first_release_date,
            b.first_release_year                       AS vn_first_release_year,
            datediff('day', em.created, a.first_vote_date)      AS days_tag_created_to_first_vote,
            datediff('day', b.first_release_date, a.first_vote_date)
                                                        AS days_release_to_first_vote
        FROM tag_vn_agg a
        LEFT JOIN tags t        ON t.id  = a.tag
        LEFT JOIN entry_meta em ON em.id = a.tag
        LEFT JOIN vn_release_bounds b ON b.vid = a.vid
    """),
    ("tag_timeline", """
        WITH bulk AS (
            SELECT mode(em.created) AS d
            FROM tags t2 JOIN entry_meta em ON em.id = t2.id
        ),
        usage AS (
            SELECT
                tag,
                count(DISTINCT vid)      AS vn_count,
                sum(votes)               AS votes,
                sum(effective_votes)     AS effective_votes,
                min(first_vote_date)     AS first_vote_date,
                max(last_vote_date)      AS last_vote_date
            FROM tag_vn_agg
            GROUP BY tag
        )
        SELECT
            t.id                                        AS tag,
            t.name,
            t.cat                                       AS tag_category,
            t.defaultspoil,
            t.searchable,
            t.applicable,
            em.created,
            em.lastmod,
            em.revision,
            em.num_edits,
            em.num_users,
            -- TRUE for legacy entries that were migrated en masse; their
            -- 'created' date reflects the migration, not the introduction.
            (em.created = (SELECT d FROM bulk))         AS created_is_bulk_import,
            coalesce(u.vn_count, 0)                     AS vn_count,
            coalesce(u.votes, 0)                        AS votes,
            coalesce(u.effective_votes, 0)              AS effective_votes,
            u.first_vote_date,
            u.last_vote_date,
            datediff('day', em.created, u.first_vote_date) AS days_created_to_first_vote,
            datediff('day', u.first_vote_date, u.last_vote_date) AS days_first_to_last_vote
        FROM tags t
        LEFT JOIN entry_meta em ON em.id = t.id
        LEFT JOIN usage u       ON u.tag = t.id
    """),
    ("tag_parent_time", """
        SELECT
            p.id                                        AS tag,
            p.parent                                    AS parent_tag,
            p.main                                      AS is_main_parent,
            child.name                                  AS tag_name,
            parent.name                                 AS parent_tag_name,
            em_child.created                            AS tag_created,
            em_parent.created                           AS parent_created,
            datediff('day', em_parent.created, em_child.created) AS days_parent_to_child
        FROM tags_parents p
        LEFT JOIN tags child    ON child.id  = p.id
        LEFT JOIN tags parent   ON parent.id = p.parent
        LEFT JOIN entry_meta em_child  ON em_child.id  = p.id
        LEFT JOIN entry_meta em_parent ON em_parent.id = p.parent
    """),
    ("tag_votes_by_day", """
        SELECT
            date,
            count(*)                                AS votes,
            count(*) FILTER (WHERE NOT ignore)      AS effective_votes,
            count(DISTINCT tag)                     AS distinct_tags,
            count(DISTINCT vid)                     AS distinct_vns,
            count(DISTINCT uid)                     AS distinct_users
        FROM tags_vn
        GROUP BY date
        ORDER BY date
    """),
    ("tag_votes_by_month", """
        SELECT
            CAST(date_trunc('month', date) AS DATE) AS month,
            count(*)                                AS votes,
            count(*) FILTER (WHERE NOT ignore)      AS effective_votes,
            count(DISTINCT tag)                     AS distinct_tags,
            count(DISTINCT vid)                     AS distinct_vns
        FROM tags_vn
        GROUP BY 1
        ORDER BY 1
    """),

    # ---- trait usage over time --------------------------------------------- #
    ("trait_char_timeline", """
        SELECT
            ct.id                                       AS char_id,
            ct.tid                                      AS trait_id,
            tr.name                                     AS trait_name,
            tr.sexual,
            tr.gid,
            ct.spoil,
            ct.lie,
            cem.created                                 AS char_created,
            cem.lastmod                                 AS char_lastmod,
            tem.created                                 AS trait_created,
            tem.lastmod                                 AS trait_lastmod,
            datediff('day', tem.created, cem.created)   AS days_trait_created_to_char_created,
            datediff('day', cem.created, tem.created)   AS days_char_created_to_trait_created
        FROM chars_traits ct
        LEFT JOIN traits tr        ON tr.id    = ct.tid
        LEFT JOIN entry_meta cem   ON cem.id   = ct.id
        LEFT JOIN entry_meta tem   ON tem.id   = ct.tid
    """),
    ("trait_timeline", """
        WITH bulk AS (
            SELECT mode(em.created) AS d
            FROM traits tr2 JOIN entry_meta em ON em.id = tr2.id
        ),
        usage AS (
            SELECT
                ct.tid                                   AS trait_id,
                count(*)                                 AS char_links,
                count(DISTINCT ct.id)                    AS char_count,
                min(em.created)                          AS first_char_created,
                max(em.created)                          AS last_char_created
            FROM chars_traits ct
            LEFT JOIN entry_meta em ON em.id = ct.id
            GROUP BY ct.tid
        )
        SELECT
            tr.id                                        AS trait_id,
            tr.name,
            tr.sexual,
            tr.gid,
            tr.gorder,
            tr.defaultspoil,
            tr.searchable,
            tr.applicable,
            em.created,
            em.lastmod,
            em.revision,
            em.num_edits,
            em.num_users,
            (em.created = (SELECT d FROM bulk))          AS created_is_bulk_import,
            coalesce(u.char_count, 0)                    AS char_count,
            coalesce(u.char_links, 0)                    AS char_links,
            u.first_char_created,
            u.last_char_created,
            datediff('day', em.created, u.first_char_created) AS days_created_to_first_char
        FROM traits tr
        LEFT JOIN entry_meta em ON em.id = tr.id
        LEFT JOIN usage u       ON u.trait_id = tr.id
    """),
    ("trait_parent_time", """
        SELECT
            p.id                                        AS trait,
            p.parent                                    AS parent_trait,
            p.main                                      AS is_main_parent,
            child.name                                  AS trait_name,
            parent.name                                 AS parent_trait_name,
            em_child.created                            AS trait_created,
            em_parent.created                           AS parent_created,
            datediff('day', em_parent.created, em_child.created) AS days_parent_to_child
        FROM traits_parents p
        LEFT JOIN traits child  ON child.id  = p.id
        LEFT JOIN traits parent ON parent.id = p.parent
        LEFT JOIN entry_meta em_child  ON em_child.id  = p.id
        LEFT JOIN entry_meta em_parent ON em_parent.id = p.parent
    """),
    ("trait_vn_usage", """
        SELECT
            ct.tid                                      AS trait_id,
            cv.vid,
            count(DISTINCT ct.id)                       AS char_count,
            min(cem.created)                            AS first_char_created,
            b.first_release_date                        AS vn_first_release_date,
            datediff('day', b.first_release_date, min(cem.created)) AS days_release_to_char
        FROM chars_traits ct
        JOIN chars_vns cv      ON cv.id = ct.id
        LEFT JOIN entry_meta cem ON cem.id = ct.id
        LEFT JOIN vn_release_bounds b ON b.vid = cv.vid
        GROUP BY ct.tid, cv.vid, b.first_release_date
    """),

    # ---- tags + traits side by side ---------------------------------------- #
    ("tag_trait_creation", """
        WITH tag_bulk AS (
            SELECT mode(em.created) AS d
            FROM tags t2 JOIN entry_meta em ON em.id = t2.id
        ),
        trait_bulk AS (
            SELECT mode(em.created) AS d
            FROM traits tr2 JOIN entry_meta em ON em.id = tr2.id
        )
        SELECT
            'tag'                       AS kind,
            t.id,
            t.name,
            CAST(t.cat AS VARCHAR)      AS category,
            em.created,
            em.lastmod,
            em.revision,
            em.num_edits,
            em.num_users,
            (em.created = (SELECT d FROM tag_bulk)) AS created_is_bulk_import
        FROM tags t
        LEFT JOIN entry_meta em ON em.id = t.id
        UNION ALL
        SELECT
            'trait',
            tr.id,
            tr.name,
            CAST(NULL AS VARCHAR),
            em.created,
            em.lastmod,
            em.revision,
            em.num_edits,
            em.num_users,
            (em.created = (SELECT d FROM trait_bulk))
        FROM traits tr
        LEFT JOIN entry_meta em ON em.id = tr.id
    """),
]

# Static lookup of VNDB vndbid prefixes (useful when joining / interpreting ids)
ID_KINDS = [
    ("c", "char"),
    ("d", "doc"),
    ("g", "tag"),
    ("i", "trait"),
    ("p", "producer"),
    ("r", "release"),
    ("s", "staff"),
    ("u", "user"),
    ("v", "vn"),
]

# Indexes that help point lookups / joins on the tag & trait analysis paths.
INDEXES: list[tuple[str, str, str]] = [
    ("idx_tags_vn_tag",        "tags_vn",      "tag"),
    ("idx_tags_vn_vid",        "tags_vn",      "vid"),
    ("idx_tags_vn_date",       "tags_vn",      "date"),
    ("idx_chars_traits_tid",   "chars_traits", "tid"),
    ("idx_chars_traits_id",    "chars_traits", "id"),
    ("idx_chars_vns_id",       "chars_vns",    "id"),
    ("idx_chars_vns_vid",      "chars_vns",    "vid"),
    ("idx_releases_vn_vid",    "releases_vn",  "vid"),
    ("idx_releases_released",  "releases",     "released"),
    ("idx_entry_meta_created", "entry_meta",   "created"),
]

# Tables whose primary key is intentionally not enforced as a DuckDB PK.
# ulist_vns holds 10M+ user list rows; its (uid, vid) ART index costs several
# hundred MB of RAM without helping analytical scans.
PK_SKIP = {"ulist_vns"}


# --------------------------------------------------------------------------- #
# Build driver
# --------------------------------------------------------------------------- #

def build(dump_dir: str, db_path: str, with_views: bool, threads: int,
          memory_limit: str | None) -> None:
    t_start = time.time()

    schema_path = os.path.join(dump_dir, "schema_plain.sql")
    tables = parse_schema(schema_path)
    log(f"dump directory : {dump_dir}")
    log(f"target database: {db_path}")
    log(f"schema         : {len(tables)} tables")

    dump_ts = read_timestamp(dump_dir)

    tmp_base = db_path + ".building"
    tmp_path = tmp_base + ".duckdb"
    for p in (tmp_path, tmp_path + ".wal"):
        if os.path.exists(p):
            os.remove(p)

    wal_original = db_path + ".wal"

    con = duckdb.connect(tmp_path)
    try:
        con.execute(f"SET threads = {int(threads)}")
        if memory_limit:
            con.execute(f"SET memory_limit = {sql_str(memory_limit)}")
        con.execute("SET preserve_insertion_order = false")

        # Python UDF used to parse PostgreSQL text/enum/uuid array literals.
        con.create_function("pg_array_to_list", parse_pg_array,
                            ["VARCHAR"], "VARCHAR[]")

        # ---------------- metadata tables ---------------- #
        con.execute("""
            CREATE TABLE _vndb_meta (
                key   VARCHAR PRIMARY KEY,
                value VARCHAR
            )
        """)
        con.execute("""
            CREATE TABLE _vndb_rowcounts (
                table_name VARCHAR PRIMARY KEY,
                row_count  BIGINT
            )
        """)
        con.execute("CREATE TABLE vndb_id_kind (kind VARCHAR PRIMARY KEY, entity VARCHAR)")
        con.executemany("INSERT INTO vndb_id_kind VALUES (?, ?)", ID_KINDS)

        # ---------------- load all tables ---------------- #
        loaded = 0
        for name, table in tables.items():
            t0 = time.time()
            header = read_data_header(dump_dir, name)
            create_sql = create_table_sql(table)
            if name in PK_SKIP and table.primary_key:
                # recreate without PK
                keep = table.primary_key
                table.primary_key = []
                create_sql = create_table_sql(table)
                table.primary_key = keep
            con.execute(create_sql)
            rows = load_table(con, table, dump_dir, header)
            con.execute("INSERT INTO _vndb_rowcounts VALUES (?, ?)", [name, rows])
            loaded += 1
            log(f"  [{loaded:2d}/{len(tables)}] {name:<24s} {rows:>10,d} rows  "
                f"{time.time() - t0:6.1f}s")

        # ---------------- indexes ---------------- #
        for idx_name, table, column in INDEXES:
            t0 = time.time()
            try:
                con.execute(
                    f"CREATE INDEX IF NOT EXISTS {quote_ident(idx_name)} "
                    f"ON {quote_ident(table)} ({quote_ident(column)})"
                )
                log(f"  index {idx_name:<24s} {time.time() - t0:5.1f}s")
            except Exception as exc:  # pragma: no cover - defensive
                log(f"  index {idx_name:<24s} SKIPPED ({exc})")

        # ---------------- views ---------------- #
        if with_views:
            for view_name, sql in VIEWS:
                body = sql.strip().rstrip(";")
                con.execute(f"CREATE OR REPLACE VIEW {quote_ident(view_name)} AS\n{body}")
            log(f"  created {len(VIEWS)} analysis views")

        # ---------------- metadata ---------------- #
        # Bulk-import ("migration") dates: the most common entry_meta.created
        # date among tags/traits.  Legacy tag/trait entries were migrated en
        # masse on that date, so their 'created' is not their introduction date.
        bulk_import = {}
        for kind, table_name in (("tag", "tags"), ("trait", "traits")):
            row = con.execute(
                f"SELECT mode(em.created) FROM {quote_ident(table_name)} e "
                f"JOIN entry_meta em ON em.id = e.id"
            ).fetchone()
            bulk_import[kind] = str(row[0]) if row and row[0] else ""

        meta = {
            "dump_timestamp": str(dump_ts),
            "dump_directory": os.path.abspath(dump_dir),
            "built_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "build_script": "build_vndb_duckdb.py",
            "duckdb_version": duckdb.__version__,
            "python_version": sys.version.split()[0],
            "table_count": str(len(tables)),
            "view_count": str(len(VIEWS) if with_views else 0),
            "tag_bulk_import_date": bulk_import.get("tag", ""),
            "trait_bulk_import_date": bulk_import.get("trait", ""),
        }
        con.executemany("INSERT INTO _vndb_meta VALUES (?, ?)", list(meta.items()))

        # ---------------- sanity check ---------------- #
        total_rows = con.execute("SELECT sum(row_count) FROM _vndb_rowcounts").fetchone()[0]
        log(f"total rows loaded: {total_rows:,}")

        con.execute("CHECKPOINT")
    finally:
        con.close()

    # ---------------- atomic swap ---------------- #
    size = os.path.getsize(tmp_path)
    if os.path.exists(db_path):
        os.remove(db_path)  # Windows: os.replace over an existing file can fail
    if os.path.exists(wal_original):
        os.remove(wal_original)
    os.replace(tmp_path, db_path)

    elapsed = time.time() - t_start
    log("")
    log(f"database written : {db_path}")
    log(f"database size    : {size / 1e6:,.1f} MB")
    log(f"elapsed          : {elapsed:,.1f}s")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build/rebuild a DuckDB database from a VNDB database dump.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--dump-dir", default=None,
                    help="VNDB dump directory (default: newest 'vndb-db-*' in CWD)")
    ap.add_argument("--db", default=DEFAULT_DB_NAME,
                    help="output DuckDB file path")
    ap.add_argument("--no-views", action="store_true",
                    help="skip creation of the analysis views")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4,
                    help="DuckDB thread count")
    ap.add_argument("--memory-limit", default=None,
                    help="DuckDB memory limit, e.g. '8GB'")
    args = ap.parse_args(argv)

    try:
        dump_dir = find_dump_dir(args.dump_dir)
        db_path = os.path.abspath(args.db)
        build(dump_dir, db_path, not args.no_views, args.threads, args.memory_limit)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
