# sme-axes — VN 的「拔作 / 剧情 / 萌」三轴分数

用 Bangumi 与 ErogameScape 社区标签做外部监督，在 VNDB 的 tag 与 release 特征上训练三个二分类器，输出每部视觉小说（VN）在三条轴上的概率与份额。

| 轴 | 监督标签 | 含义 | matched 域 AUC |
|---|---|---|---:|
| **E** | `bg_nukige` | 拔作 | 0.934 |
| **S** | `bg_story_family` | 剧情族（剧情 / 泣 / 郁 / 燃 / 悬疑 / 科幻…） | 0.842 |
| **M** (v1) | `bg_fei_moe` | 废萌（窄口径） | 0.864 |
| **M** (v3) | `bg_fei_moe` + `egs_moe` | 萌作 | 0.837 |

三条轴互相独立，所以除概率 `p_E / p_S / p_M` 还输出"份额"。份额必须先归一，且**只在 18+ 作品上算**：

```
g_X = p_X / (p_E + p_S + p_M)       仅 has18 == 1 的作品
```

不分层的话，"剧情"就退化成"没有性描写"——非 18+ 作品的 `p_E` 会塌到 0，
argmax 默认落到 S（实测这些作品的均值 `g_S = 0.751`）。

完整公式、常数与判定阈值见 **[`docs/SME_CALC.md`](docs/SME_CALC.md)**。

## 三个口径

| 口径 | 年份项 | M 轴标签 |
|---|---|---|
| `v1_linear` | 三轴都用线性 `first_release_year` | Bangumi 废萌 |
| **`v2_hybrid`** | **只有 M 轴去掉年份项** | Bangumi 废萌 |
| **`v3_egs`** | 三轴都保留年份项 | **Bangumi 废萌 + EGS `萌えゲー`** |

`bg_fei_moe` 是 2010 年代才成型的评价词，2005 年前几乎无正例（≤2004 全匹配域只有 6 个）。年份项因此学到的是"标签可得性"，却对有内容的早期作品是净负贡献，把 ≤1994 的 `p_M` 封在 0.086。`v2` 直接删掉 M 的年份项：天花板升到 0.201，而"同内容、只改年份"的曲线被拉平：

| 年份 | 1992 | 1998 | 2006 | 2015 | 2020 |
|---|---:|---:|---:|---:|---:|
| `v1` `p_M` | 0.091 | 0.106 | 0.129 | 0.161 | 0.182 |
| `v2` `p_M` | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 |

**不要把"删年份"套到 E/S 上**：年份项也在替 E 压低、替 S 抬高，整轴删掉会把 18+ 作品的 S 主导从 7,373 砍到 3,758。只改 M。

### v3：把缺失的标签补进去

从 ErogameScape 的 POV（标签）系统取 `萌えゲー`（POV 33，2002-06 起）当 M 的第二个监督源：

```
positive   egs_moe >= 3                     (1,081 部，其中 <=2004 有 190 部，Bangumi 只有 6 个)
negative   egs_moe == 0 且 egs_pov >= 20     ("有把握的缺席"，5,674 部)
abstain    其余一律不进训练（不是负例！）
```

**结果**（E/S 逐位不变，只改 M；`artifacts/metrics_v3.csv`）：

| 变体 | 年份系数 | Bangumi AUC (clean / matched) | ≤1994 `max p_M` | 早段 190 部均值 `p_M` | 剂量倍率 2020/1992 |
|---|---|---:|---:|---:|---:|
| `v1_linear` | +0.219 | 0.906 / 0.864 | 0.086 | 0.061 | 2.01× |
| `v2_hybrid` | — | 0.887 / 0.850 | 0.201 | 0.096 | 1.00× |
| **`v3_egs`** | **+0.068** | 0.867 / 0.826 | **0.293** | 0.128 | 1.23× |
| **`v3_egs_w050`**（推荐默认） | +0.090 | 0.883 / **0.837** | 0.227 | 0.110 | 1.33× |
| `v3_egs_noyear`（统一萌读法） | — | 0.854 / 0.819 | **0.325** | **0.139** | **1.00×** |
| `v3_egs_early`（只补 ≤2004） | +0.123 | 0.869 / 0.836 | **0.410** | **0.143** | 1.46× |

**代价与适用边界**：

- 换出去的是 Bangumi 拟合度（AUC −0.03~−0.05）。两套标签在 1,879 部重叠作品上 κ 只有 **0.259**，
  所以 v3 是把 M 从「Bangumi 废萌」**重新定义**为「萌作」，**绝对值不可与 v1 混用**。
- 晚段天花板压缩（2015–19：0.913 → 0.733）；依赖 `g_M ≥ 0.40` 这类绝对阈值的下游规则要重标，
  依赖年代内 `pr_M` 则不受影响。
- `pov_min` 的敏感性：>30 会让负例只剩热门作、年份系数反号。3 票 / 20 票 落在平坦区（邻域内 Bangumi AUC 波动 ≤0.011）。

## 用法

```bash
pip install -e .          # 或 pip install numpy pandas

# 1) 两个 DuckDB（VNDB dump / Bangumi Archive）；见下一节
python scripts/build_vndb_duckdb.py                 # -> vndb.duckdb
python scripts/build_galgame_duckdb.py              # -> galgame.duckdb

# 2) 特征表（见下一节）；已有就直接跳过
python scripts/build_bangumi_map.py --vndb data/vndb.duckdb --bangumi data/galgame.duckdb \
    --subject-jsonlines data/subject.jsonlines --out data
python scripts/build_vn_dataset.py  --vndb data/vndb.duckdb --bangumi data/galgame.duckdb --out data

# 3) 打分（v1 / v2）
python -m sme.cli fit --features data/vn_features.csv --out out --variants v2_hybrid

# 4) v3 需要 EGS 的 POV 票数（一次性取数，之后纯本地）
python scripts/build_egs_pov.py                     # -> data/egs_pov.csv（会弹出一次浏览器）
python -m sme.cli fit --features data/vn_features.csv --out out \
    --variants v3_egs_w050 --egs-labels data/egs_pov.csv

# 复现 v1/v2 与全部年份修正 + v3 五个变体
python -m sme.cli fit --features data/vn_features.csv --out out --variants all
```

`--out` 里会得到：

| 文件 | 内容 |
|---|---|
| `scores_<variant>.csv` | `vid, era, has18, p_E/p_S/p_M, g_E/g_S/g_M, pr_E/pr_S/pr_M` |
| `metrics.csv` | 折外 AUC（干净域 / matched 域）、Platt 系数、年份系数 |
| `ceiling.csv` | 每个年代各轴可达的最大 `p` |
| `era_profile.csv` | 每个年代的均值、`p_M≥0.10` 占比、各轴主导率 |
| `dose_response.csv` | 同一份"平均萌作"内容、只改年份的 `p_M` |
| `labels.csv` | 18+ 作品的主导标签计数 |

`pr_*` 是**年代内百分位**。2010 年前请用它而不是绝对阈值：`pr_M ≥ 0.95`（该年代 M 前 5%，
约等于 `g_M ≥ 0.36–0.43`）比 `g_M ≥ 0.40` 稳。永不跨年代比较 `p_M` 绝对值。

## 数据

仓库不含数据，也没有逐作品分数（见"分发现状"）。**来源**：

| 需要 | 从哪来 |
|---|---|
| VNDB 全库 | <https://vndb.org/d14> 的官方 dump → `scripts/build_vndb_duckdb.py` → `vndb.duckdb` |
| Bangumi Galgame 条目 / 标签 | <https://github.com/bangumi/Archive>（每周 dump）→ `scripts/build_galgame_duckdb.py` → `galgame.duckdb` + `subject.jsonlines` |
| **EGS POV 票数（v3）** | `scripts/build_egs_pov.py` → `data/egs_pov.csv`（`vid,egs_moe,egs_pov`）。走 ErogameScape 的 SQL 表单，访问方式/上游见 **[`docs/EGS_SQL.md`](docs/EGS_SQL.md)** |

## 分发现状

- `data/`、`out/` 不进版本库：特征表 35 MB、分数表 7–11 MB，留在 git 历史里只会膨胀，且逐作品的 18+ 分类结果不适合作为公开列表传播。
- `artifacts/` 只有 6 个汇总表（每个几 KB），够核对结果，不含任何单部作品的信息
  （`metrics.csv` / `ceiling.csv` / `era_profile.csv` / `dose_response.csv` 是 v1 的，`metrics_v3.csv` / `ceiling_v3.csv` 是 v3 四个变体的）。

## 已知限制

1. **匹配域只有 6%**：能映射到 Bangumi 的 3,874 / 67,682 部明显更热门、更偏 2010 年代，全库分数是外推。
2. **top-11 截断**：Bangumi 每个条目最多 11 个 tag，"无标签"不等于"没有这个内容"；正例 71–93% 落在截断条目。
3. **M 是窄口径**：`bg_fei_moe` 不等于全部萌系；2005 年前几乎没有定义域，早期只读 `pr_M`。
4. **S 是宽混合标签**：含泣系 / 郁 / 燃 / 悬疑 / 科幻；它测"剧情密度"不是"非拔作"（`euphoria` 同时 `p_S=0.998`、`p_E=0.465`）。
5. **"全年龄"不是题材轴**：`bg_allages` 在该域内基本等价于 `has18==0`，已从题材判定中移除。
6. **v3 换了标签定义，不是加了样本**：EGS `萌えゲー` 与 Bangumi `废萌` 在 1,879 部重叠作品上κ = 0.259（一致率 71%）。v3 的 M 是宽泛的「萌作」，Bangumi 口径的 AUC 会掉 0.03–0.05；**v3 与 v1 的 `p_M` 绝对值不可比**，跨口径只能比方向与相对排序。
7. **EGS 补得上 2000 年后，补不上 1990 年代**：`萌えゲー` POV 登记于 2002-06，1999 年前作品只占全部萌票的 1.5%（≤1994 仅 19 部有萌票）。所以 v3 解锁的是 2000–2009 那一段。

## 目录

```
src/sme/core.py        86 维设计矩阵、IRLS logistic（可选样本权重）、Platt、基率对齐、AUC
src/sme/egs.py         EGS POV 标签（正/负/弃权规则、按 vid 对齐）
src/sme/cli.py         五个 v1/v2 变体 + 五个 v3 变体、g_* 份额、年代内百分位、诊断输出
scripts/               dump -> 映射 -> 特征表；EGS 取数
  build_vndb_duckdb.py       VNDB dump -> vndb.duckdb
  build_galgame_duckdb.py    Bangumi Archive -> galgame.duckdb
  build_bangumi_map.py       Bangumi subject -> VNDB vid
  build_vn_dataset.py        vn_features.csv
  build_egs_pov.py           EGS POV -> egs_pov.csv
  egs_sql.py / egs_probe.py  EGS 客户端与可用性探针
  queries/                   取数 SQL（三条 EGS + 若干）
docs/SME_CALC.md       计算规范（中文）
docs/EGS_SQL.md        EGS SQL 访问方式与上游仓库
artifacts/             参考产物：metrics / ceiling / era_profile / dose_response (+ v3 两张)
tests/test_core.py     不依赖数据的自检：python tests/test_core.py
tests/test_egs.py      EGS 标签与 v3 变体的自检：python tests/test_egs.py
```

## 许可

代码 MIT。数据来自 [VNDB](https://vndb.org/d14) 与 [Bangumi Archive](https://github.com/bangumi/Archive)，不随本仓库分发；使用前请自行确认两站条款。本仓库涉及 18+ 作品的分类，请自行判断使用场景。