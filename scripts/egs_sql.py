"""ErogameScape「SQL for erogamer」客户端。

背景：2026-11 之后站点迁移到 erogamescape.org 并套上了 Cloudflare 托管挑战，
普通 requests / curl 会拿到 403 + Turnstile，必须先用真实浏览器过一次挑战拿到
cf_clearance，之后才能用普通 HTTP 反复查询。

用法：
    python egs_sql.py --check                      # 检查会话是否可用
    python egs_sql.py --bootstrap                  # 强制用浏览器重新取 cf_clearance
    python egs_sql.py "select count(*) from gamelist"
    python egs_sql.py --file queries/brand_ranking.sql --csv out.csv

作为库用：
    from egs_sql import query
    cols, rows = query("select id, gamename from gamelist limit 5")
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from bs4 import BeautifulSoup
from curl_cffi import requests as creq

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
SESSION_FILE = CACHE / "session.json"

BASE = "https://erogamescape.org/~ap2/ero/toukei_kaiseki"
FORM_URL = f"{BASE}/sql_for_erogamer_form.php"
REFERER = FORM_URL
ORIGIN = "https://erogamescape.org"

# 没有会话时用的兜底 UA（真正使用时以浏览器实测到的 UA 为准，cf_clearance 与之绑定）
FALLBACK_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
               "(KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0")

CHALLENGE_MARKS = ("Just a moment", "しばらくお待ちください", "cf-mitigated", "Attention Required")


class EGSError(RuntimeError):
    pass


class ChallengeRequired(EGSError):
    pass


# --------------------------------------------------------------------------- 会话
def _load_session() -> dict | None:
    if not SESSION_FILE.exists():
        return None
    try:
        data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if data.get("cookies") else None


def _save_session(cookies: list[dict], ua: str) -> None:
    CACHE.mkdir(exist_ok=True)
    SESSION_FILE.write_text(
        json.dumps({"cookies": cookies, "ua": ua, "saved_at": time.time()},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")


def _cookie_dict(session: dict) -> dict[str, str]:
    return {c["name"]: c["value"] for c in session.get("cookies", [])}


def _looks_challenged(text: str) -> bool:
    return any(m in text for m in CHALLENGE_MARKS) and "query_result" not in text


def bootstrap_session(headed: bool = True, timeout: int = 90) -> dict:
    """用本机 Edge 过一次 Cloudflare 挑战，拿到 cf_clearance 并落盘。"""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:  # pragma: no cover
        raise EGSError("需要 playwright：pip install playwright") from e

    CACHE.mkdir(exist_ok=True)
    print("[bootstrap] 启动 Edge（会弹出一个窗口，等它自己消失即可）…", file=sys.stderr)

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="msedge", headless=not headed,
                                        args=["--disable-blink-features=AutomationControlled"])
        except Exception:
            browser = p.chromium.launch(headless=not headed)
        ctx = browser.new_context(locale="ja-JP", timezone_id="Asia/Tokyo",
                                  viewport={"width": 1280, "height": 900})
        page = ctx.new_page()
        page.goto(FORM_URL, wait_until="domcontentloaded", timeout=60_000)

        deadline = time.time() + timeout
        while time.time() < deadline:
            if page.locator("textarea").count() > 0:
                break
            # 托管挑战里有个 Turnstile 复选框，点一下能显著提高通过率
            for fr in [f for f in page.frames if "challenges.cloudflare.com" in (f.url or "")]:
                try:
                    box = fr.locator("body").first.bounding_box()
                    if box:
                        page.mouse.click(box["x"] + box["width"] / 2,
                                         box["y"] + box["height"] / 2)
                except Exception:
                    pass
            time.sleep(2)

        if page.locator("textarea").count() == 0:
            browser.close()
            raise ChallengeRequired(
                f"{timeout}s 内没能通过 Cloudflare 挑战；请用 --headed，"
                "或直接在本机 Edge 里手动打开一次该页面")

        ua = page.evaluate("navigator.userAgent")
        cookies = ctx.cookies(FORM_URL)
        browser.close()

    if not any(c["name"] == "cf_clearance" for c in cookies):
        raise ChallengeRequired("页面打开了但没有 cf_clearance，会话无法复用")
    _save_session(cookies, ua)
    print(f"[bootstrap] 成功：cf_clearance 已保存 → {SESSION_FILE}", file=sys.stderr)
    return _load_session() or {}


def ensure_session(interactive: bool = True, refresh: bool = False) -> dict:
    sess = None if refresh else _load_session()
    if sess and _session_alive(sess):
        return sess
    if not interactive:
        raise ChallengeRequired("本地没有可用的 cf_clearance 会话，先跑 --bootstrap")
    return bootstrap_session()


def _session_alive(sess: dict) -> bool:
    """拿一个极轻量的请求探一下，避免拿过期 cookie 打服务器。"""
    try:
        r = creq.get(FORM_URL, impersonate="chrome", timeout=30,
                     headers={"User-Agent": sess.get("ua") or FALLBACK_UA},
                     cookies=_cookie_dict(sess))
    except Exception:
        return False
    return r.status_code == 200 and not _looks_challenged(r.text)


# --------------------------------------------------------------------------- 查询
def _post(sql: str, sess: dict, timeout: int = 120):
    return creq.post(
        FORM_URL, data={"sql": sql}, impersonate="chrome", timeout=timeout,
        cookies=_cookie_dict(sess),
        headers={
            "User-Agent": sess.get("ua") or FALLBACK_UA,
            "Origin": ORIGIN,
            "Referer": REFERER,
            "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )


def parse_result(html: str) -> tuple[list[str], list[list[str]]]:
    soup = BeautifulSoup(html, "html.parser")
    box = soup.find(id="query_result")
    if box is None:
        raise EGSError("没有找到 #query_result，页面结构可能变了")

    header = box.find(id="query_result_header")
    if header is not None and "エラー" in header.get_text():
        main = box.find(id="query_result_main")
        detail = main.get_text("\n", strip=True) if main else ""
        raise EGSError(f"SQL 执行报错：{header.get_text(strip=True)} {detail}".strip())

    table = box.find("table")
    if table is None:
        return [], []
    trs = table.find_all("tr")
    if not trs:
        return [], []
    cols = [c.get_text(strip=True) for c in trs[0].find_all(["th", "td"])]
    rows = [[c.get_text(strip=True) for c in tr.find_all(["td", "th"])] for tr in trs[1:]]
    return cols, rows


def query(sql: str, interactive: bool = True, refresh: bool = False,
          retries: int = 1) -> tuple[list[str], list[list[str]]]:
    """执行一条 SQL，返回 (列名, 数据行)。遇到挑战会自动重建会话后重试一次。"""
    sess = ensure_session(interactive=interactive, refresh=refresh)
    for attempt in range(retries + 1):
        r = _post(sql, sess)
        if r.status_code == 200 and not _looks_challenged(r.text):
            return parse_result(r.text)
        if r.status_code in (403, 503) or _looks_challenged(r.text):
            if attempt == retries:
                raise ChallengeRequired("Cloudflare 挑战再次拦截，cf_clearance 已失效")
            sess = ensure_session(interactive=interactive, refresh=True)
            continue
        r.raise_for_status()
    raise EGSError("查询失败")


# --------------------------------------------------------------------------- CLI
def _print_table(cols, rows, limit=20) -> None:
    if not cols:
        print("（无结果集）")
        return
    widths = [max(len(str(c)), *(len(str(r[i])) if i < len(r) else 0 for r in rows[:200]))
              for i, c in enumerate(cols)]
    print(" | ".join(str(c).ljust(w) for c, w in zip(cols, widths)))
    print("-+-".join("-" * w for w in widths))
    for r in rows[:limit]:
        print(" | ".join((str(r[i]) if i < len(r) else "").ljust(w)
                         for i, w in enumerate(widths)))
    if len(rows) > limit:
        print(f"… 共 {len(rows)} 行，只显示前 {limit} 行")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ErogameScape SQL 客户端")
    ap.add_argument("sql", nargs="?", help="直接给一条 SQL")
    ap.add_argument("--file", type=Path, help="从 .sql 文件读取")
    ap.add_argument("--csv", type=Path, help="把结果写成 CSV")
    ap.add_argument("--check", action="store_true", help="只检查会话可用性")
    ap.add_argument("--bootstrap", action="store_true", help="强制重建浏览器会话")
    ap.add_argument("--headless", action="store_true", help="bootstrap 时用无头浏览器")
    ap.add_argument("--limit", type=int, default=20, help="终端预览行数")
    args = ap.parse_args(argv)

    if args.bootstrap:
        bootstrap_session(headed=not args.headless)
        return 0

    if args.check:
        sess = _load_session()
        if not sess:
            print("没有缓存会话：需要先 --bootstrap")
            return 1
        ok = _session_alive(sess)
        age = (time.time() - sess.get("saved_at", 0)) / 3600
        print(f"会话缓存：{SESSION_FILE}（{age:.1f} 小时前建立）")
        print("可用" if ok else "已失效（需要 --bootstrap 重建）")
        return 0 if ok else 1

    sql = args.sql
    if args.file:
        sql = args.file.read_text(encoding="utf-8-sig")
    if not sql:
        ap.error("请给一条 SQL 或用 --file")

    t0 = time.time()
    cols, rows = query(sql)
    dt = time.time() - t0
    print(f"-- {len(rows)} 行 / {dt:.1f}s", file=sys.stderr)
    _print_table(cols, rows, args.limit)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rows)
        print(f"-- 已写入 {args.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except EGSError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(2)
