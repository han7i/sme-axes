# ErogameScape SQL：访问方式与上游

`sme-axes` 的 `v3_*` 变体需要 ErogameScape 的 POV（タグ）票数。这份文档记录**怎么取**、
**为什么这么取**，以及**这些来源是谁的**。

---

## 1. 端点与现状（2026-12）

| 项目 | 值 |
|---|---|
| 站点 | <https://erogamescape.org> |
| 表单 | `https://erogamescape.org/~ap2/ero/toukei_kaiseki/sql_for_erogamer_form.php` |
| 方法 | `POST`，form 字段 `sql`，只读 SQL |
| 后端 | PostgreSQL（服务端先跑 `EXPLAIN` 再执行，所以 DDL/DML 走不通） |
| 单条上限 | **10 秒**，超时被中断（表单页原文：「SQLの実行に10秒以上時間がかかった場合、実行を中断します」） |
| 旧域名 | `erogamescape.dyndns.org` —— 2026 年起 TLS 握手读到 0 字节即断（服务端侧，叠加 11-28 宕机与 12-04 约 1.5 万 IP 的海量访问），**不要再用** |

**Cloudflare**：新域名站在 Cloudflare 托管挑战（Turnstile）后面。实测：

| 方式 | 结果 |
|---|---|
| `requests` / `curl` | 403 + `cf-mitigated: challenge` |
| `curl_cffi` 各种浏览器指纹 | 403（托管挑战要执行 JS，指纹不够） |
| 无头浏览器 | 过不了（UA 带 `HeadlessChrome`） |
| **有头 Edge + 点一下 Turnstile** | 通过，拿到 `cf_clearance` |
| **`cf_clearance` 交给 `curl_cffi` 复用** | 200，1–2 秒/次 |

所以流程是「一次浏览器换长期 HTTP」。`cf_clearance` 与**出口 IP + UA** 绑定，换代理就作废；
会话缓存放在 `scripts/.cache/session.json`。

**礼貌条款**：站点 2026-12-04 刚被约 1.5 万个 IP 打过，运营者在重启服务器。批处理请串行、
查询写小（本仓库故意把一次大 CTE 拆成三条轻查询：6.0 / 3.3 / 5.5 秒，而不是一条 26.7 秒）。

---

## 2. 用到的表

| 表 | 内容 |
|---|---|
| `gamelist` | 作品视图（`id`, `gamename`, `sellday`, `count2`, `median`, **`vndb`**） |
| `povlist` | 215 个 POV，20 个 `system_group`（`id`, `title`, `number_of_user`, `tourokubi`） |
| `povgroups` | 一行 = 一个用户对一个作品打的一个 POV（`uid`, `pov`, `game`, `rank` ∈ {A,B,C}） |
| `povgroups_toukei` | 聚合票数（`pov`, `game`, `rank`, `count`）；`count` 是**人数**，A/B/C 是强度档 |

`gamelist.vndb` 存 `'v4102'` 这种字符串，是 EGS ↔ VNDB 的唯一桥（约 66% 的 POV 作品能映射）。

关键 POV：**`id = 33`「萌えゲー」**（4,885 人，登记日 2002-06-05）。同族的还有
`65 癒し系`、`134 魅力的なヒロイン`、`57 シナリオがいいゲーム`、`67 感動した`、`1 おかずに使える`。

⚠️ **`萌えゲー` 不等于 Bangumi 的「废萌」**：它是「角色可爱」的直感投票，`沙耶の唄` 也有 28 票。
两套标签在 1,879 部重叠作品上的 Cohen's κ 只有 **0.259**。所以 `v3_*` 是把 M 重新定义成
「统一萌」，不是"给废萌加了更多样本"。

---

## 3. 三条查询

`scripts/queries/`：

| 文件 | 输出 | 典型耗时 |
|---|---|---|
| `egs_pov_ids.sql` | `id, vndb`（20,014 行，有 VNDB 链接的作品） | 5.5 s |
| `egs_pov_totals.sql` | `game, egs_pov`（全 215 个 POV 的票数合计，20,856 行） | 6.0 s |
| `egs_pov_moe.sql` | `game, egs_moe`（仅 POV 33，3,415 行） | 3.3 s |

`scripts/build_egs_pov.py` 跑完三条、按 `vid` 去重（同一 VN 的多个 EGS 条目取 POV 票数最多者），
写 `data/egs_pov.csv`（`vid,egs_moe,egs_pov`，13,858 行）。

---

## 4. 上游：这些脚本和结论是从谁那儿来的

**接口本身**：ErogameScape 由个人运营（ひろいん / `egamescape@gmail.com`），SQL 表单是站方提供的
公开功能，没有正式的 API 文档；表结构靠 `information_schema` 与实测反推。**本仓库不隶属于站方**，
问询请勿打扰运营者。

**代码与查询的参考**（GitHub，`q=erogamescape` 共 19 个仓库，按与本项目的关系排序）：

| 仓库 | ★ | 语言 | 最近推送 | 与本项目的关系 |
|---|---|---|---|---|
| [`bluekani/ErogamescapeSQL`](https://github.com/bluekani/ErogamescapeSQL) | 2 | Python | 2026-12-10 | **最直接的上游**：已改用 `erogamescape.org`，`requests` + BeautifulSoup 解析 `#query_result`；`scripts/egs_sql.py` 的解析逻辑与之一致，另加了 Cloudflare 会话复用 |
| [`wilhellmina/erogamescape_sql_query`](https://github.com/wilhellmina/erogamescape_sql_query) | 0 | — | 2026-09 | SQL 查询集（品牌榜 / 年别汇总 / 剧本家榜），本项目未直接使用但思路相同 |
| [`roronya/sqlforerogamer`](https://github.com/roronya/sqlforerogamer) | 0 | Python | 2019-11 | 旧域名时代的 SQL 客户端库 |
| [`roronya/erogamescape`](https://github.com/roronya/erogamescape) | 2 | Python | 2016-03 | 旧域名的 toukei_kaiseki 封装 |
| [`hiroin/erogamescape-site-management`](https://github.com/hiroin/erogamescape-site-management) | 0 | PHP | 2023-09 | 运营者本人的站务脚本，读表结构的好材料 |
| [`ryoha000/exES`](https://github.com/ryoha000/exES) | 1 | TypeScript | 2026-11 | 浏览器扩展；跑在浏览器里天然过 Cloudflare，可作替代路线 |
| [`minuspiral/playnite-with-erogamescape`](https://github.com/minuspiral/playnite-with-erogamescape) | 3 | C# | 2026-07 | Playnite 元数据插件 |
| [`loicpirez/VN-Collection`](https://github.com/loicpirez/VN-Collection) | 1 | TypeScript | 2026-12 | 自托管 VN 库，读 EGS |
| [`markzhai/ErogameScape-Mining`](https://github.com/markzhai/ErogameScape-Mining) | 7 | Python | 2013-11 | 早期爬虫 + 挖掘，star 最多但已过时 |
| [`wing0wind/erogeview`](https://github.com/wing0wind/erogeview) | 3 | C# | 2014-04 | 老爬虫 |
| [`takusan23/ErogameScapeDroid`](https://github.com/takusan23/ErogameScapeDroid) | 0 | Kotlin | 2021-06 | Android 客户端 |
| [`fabon-f/erogamescape.rb`](https://github.com/fabon-f/erogamescape.rb) | 0 | Ruby | 2024-10 | 爬虫 |
| [`DKL1231/ErogeScoreDiscordBot`](https://github.com/DKL1231/ErogeScoreDiscordBot) | 0 | Python | 2023-10 | EGS / VNDB 分数 bot |

**没有任何一个上游处理 Cloudflare 挑战**——`egs_sql.py` 的会话层是这里新加的。
若只想读公开数据、不想写代码，用浏览器扩展路线（`exES`）最省事。

---

## 5. 本仓库里的文件

```
scripts/egs_sql.py          EGS 客户端：cf_clearance 缓存 / 挑战自愈 / 结果解析 / CLI
scripts/egs_probe.py        可用性探针：DNS(DoH) → TCP → TLS → CF → 会话 → 实查
scripts/queries/egs_pov_*.sql   三条取数 SQL
scripts/build_egs_pov.py    跑三条 SQL → data/egs_pov.csv
scripts/.cache/            会话缓存（git 忽略）
```

依赖（只有这些脚本需要，拟合不需要）：`beautifulsoup4 curl_cffi playwright`，以及一个本机
Edge/Chrome 用于首次握手。

```bash
python scripts/build_egs_pov.py            # 首次会弹出一次浏览器
python scripts/build_egs_pov.py --bootstrap # 强制换会话
python scripts/egs_probe.py                # 只看链路状态
```
