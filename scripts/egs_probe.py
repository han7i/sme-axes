"""ErogameScape SQL 可用性探针。

逐层检查：DNS(DoH) → TCP → TLS → Cloudflare 挑战 → 会话 → 实际 SQL。
    python probe.py            # 只测本机链路
    python probe.py --global   # 额外用 check-host.net 从境外节点验证（约 20 秒）

结论会打印成一张表，同时写入 probe_report.json。
"""
from __future__ import annotations

import argparse
import json
import socket
import ssl
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

OLD_HOST = "erogamescape.dyndns.org"   # 旧域名（dyndns）
NEW_HOST = "erogamescape.org"          # 2026 年后的新域名（Cloudflare 后面）
PATH_SQL = "/~ap2/ero/toukei_kaiseki/sql_for_erogamer_form.php"
CHALLENGE_MARKS = ("Just a moment", "しばらくお待ちください", "cf-mitigated")

report: dict[str, object] = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def doh(name: str, timeout: int = 15) -> list[str]:
    """用 Cloudflare DoH 取真实 A 记录，绕开本地 fake-ip DNS。"""
    url = f"https://cloudflare-dns.com/dns-query?name={name}&type=A"
    req = urllib.request.Request(url, headers={"accept": "application/dns-json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return [a["data"] for a in data.get("Answer", []) if a.get("type") == 1]


def probe_tls(ip: str, sni: str, port: int = 443, timeout: float = 12.0) -> dict:
    """裸 socket 做一次 TLS 握手，判断是"端口不通"还是"握手被打断"。"""
    t0 = time.time()
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    try:
        with socket.create_connection((ip, port), timeout=timeout) as sock:
            tcp = time.time() - t0
            with ctx.wrap_socket(sock, server_hostname=sni) as ss:
                return {"tcp_ok": True, "tcp_ms": round(tcp * 1000),
                        "tls_ok": True, "tls_ms": round((time.time() - t0) * 1000),
                        "tls_version": ss.version()}
    except ssl.SSLError as e:
        return {"tcp_ok": True, "tcp_ms": round((time.time() - t0) * 1000),
                "tls_ok": False, "error": f"SSL: {getattr(e, 'reason', e)}"}
    except OSError as e:
        return {"tcp_ok": False, "error": f"{type(e).__name__}: {e}"}


def http_probe(url: str, cookies: dict | None = None, ua: str | None = None) -> dict:
    from curl_cffi import requests as creq
    hdrs = {"Accept-Language": "ja"}
    if ua:
        hdrs["User-Agent"] = ua
    try:
        t0 = time.time()
        r = creq.get(url, impersonate="chrome", timeout=30, headers=hdrs,
                     cookies=cookies or {})
        body = r.text
        return {"status": r.status_code, "ms": round((time.time() - t0) * 1000),
                "cf_mitigated": r.headers.get("cf-mitigated"),
                "cf_ray": r.headers.get("cf-ray"),
                "challenge": any(m in body for m in CHALLENGE_MARKS),
                "bytes": len(body)}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:120]}"}


def check_global(url: str, nodes: int = 6) -> dict:
    """用 check-host.net 从多个境外节点发 HTTP 请求，判断是不是只有本机不行。"""
    api = "https://check-host.net"
    hdrs = {"Accept": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) egs-sql-probe/1.0"}
    q = f"{api}/check-http?host={urllib.parse.quote(url, safe='')}&max_nodes={nodes}"
    req = urllib.request.Request(q, headers=hdrs)
    with urllib.request.urlopen(req, timeout=30) as r:
        rid = json.loads(r.read().decode())["request_id"]
    time.sleep(14)
    req = urllib.request.Request(f"{api}/check-result/{rid}", headers=hdrs)
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.loads(r.read().decode())
    out = {}
    for node, v in res.items():
        if not v:
            out[node] = "pending"
        elif isinstance(v[0], list) and len(v[0]) >= 4:
            out[node] = f"HTTP {v[0][3]} ({v[0][1]:.2f}s)"
        elif v[0] is None:
            out[node] = "no reply"
        else:
            out[node] = str(v[0])[:60]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--global", dest="glob", action="store_true",
                    help="用 check-host.net 境外节点交叉验证")
    args = ap.parse_args()

    ok_layers: list[str] = []

    # 1) DNS
    print("== 1. DNS (DoH, 绕开本地 fake-ip) ==")
    for host in (OLD_HOST, NEW_HOST):
        try:
            ips = doh(host)
        except Exception as e:
            ips = []
            print(f"  {host:<28} DoH 查询失败: {e}")
        report[f"dns_{host}"] = ips
        print(f"  {host:<28} -> {', '.join(ips) or '无 A 记录'}")

    # 2) 旧域名 TCP/TLS
    print("\n== 2. 旧域名 TCP/TLS ==")
    old_ips = report.get(f"dns_{OLD_HOST}") or []
    for ip in old_ips:
        r = probe_tls(ip, OLD_HOST)
        report[f"tls_{OLD_HOST}"] = r
        if r.get("tls_ok"):
            print(f"  {ip:<16} TCP {r['tcp_ms']}ms / TLS {r['tls_version']} 正常")
            ok_layers.append("old-tls")
        else:
            print(f"  {ip:<16} TCP {'ok' if r.get('tcp_ok') else 'FAIL'} → {r.get('error')}")

    # 3) 新域名 Cloudflare 层
    print("\n== 3. 新域名 HTTP（无会话）==")
    bare = http_probe(f"https://{NEW_HOST}{PATH_SQL}")
    report["http_bare"] = bare
    if bare.get("error"):
        print(f"  请求失败: {bare['error']}")
    else:
        flag = "CF 挑战" if bare["challenge"] or bare["cf_mitigated"] else "放行"
        print(f"  HTTP {bare['status']} / {bare['ms']}ms / {flag} "
              f"/ cf-ray={bare.get('cf_ray')}")

    # 4) 带缓存的 cf_clearance
    print("\n== 4. 本机会话（.cache/session.json）==")
    try:
        import egs_sql
        sess = egs_sql._load_session()
        if not sess:
            print("  没有缓存会话 → 需要 python egs_sql.py --bootstrap")
            report["session"] = "missing"
        else:
            alive = egs_sql._session_alive(sess)
            report["session"] = "alive" if alive else "expired"
            age = (time.time() - sess.get("saved_at", 0)) / 3600
            print(f"  {'可用' if alive else '已失效'}（{age:.1f} 小时前建立）")
            if alive:
                cols, rows = egs_sql.query("select count(*) as n from gamelist",
                                           interactive=False)
                report["sql_ok"] = {"columns": cols, "rows": rows[:3]}
                print(f"  实际 SQL: select count(*) as n from gamelist → {rows[0][0]} 件")
                ok_layers.append("sql")
    except Exception as e:
        print(f"  失败: {type(e).__name__}: {e}")
        report["session_error"] = str(e)

    # 5) 境外节点交叉验证
    if args.glob:
        print("\n== 5. 境外节点交叉验证 (check-host.net) ==")
        for host in (OLD_HOST, NEW_HOST):
            try:
                res = check_global(f"https://{host}{PATH_SQL}")
                report[f"global_{host}"] = res
                for node, v in res.items():
                    print(f"  {node:<34} {v}")
            except Exception as e:
                print(f"  {host} 检测失败: {e}")

    # 结论
    print("\n== 结论 ==")
    usable = "sql" in ok_layers
    report["sql_usable"] = usable
    if usable:
        print("  ✅ 本机可以查询 EGS SQL（需浏览器过挑战拿 cf_clearance，之后可纯 HTTP）")
    else:
        print("  ❌ 本机当前无法查询 EGS SQL")
        print("     下一步：python egs_sql.py --bootstrap")
    (HERE / "probe_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  详细结果 → {HERE / 'probe_report.json'}")
    return 0 if usable else 1


if __name__ == "__main__":
    import urllib.parse  # noqa: F401  (check_global 内使用)
    sys.exit(main())
