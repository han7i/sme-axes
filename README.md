# sme-axes — VN 的「拔作 / 剧情 / 萌」三轴分数

用 Bangumi 社区标签做外部监督，在 VNDB 的 tag 与 release 特征上训练三个二分类器，
输出每部视觉小说（VN）在三条轴上的概率与份额。

| 轴 | 监督标签 | 含义 | matched 域 AUC |
|---|---|---|---:|
| **E** | `bg_nukige` | 拔作 | 0.934 |
| **S** | `bg_story_family` | 剧情族（剧情 / 泣 / 郁 / 燃 / 悬疑 / 科幻…） | 0.842 |
| **M** | `bg_fei_moe` | 废萌（窄口径） | 0.864 |

三条轴互相独立（同一部作品可以既是萌系又是剧情，拔作也能有剧情线），所以除概率
`p_E / p_S / p_M` 还输出"份额"。份额必须先归一，且**只在 18+ 作品上算**：

```
g_X = p_X / (p_E + p_S + p_M)       仅 has18 == 1 的作品
```

不分层的话，"剧情"就退化成"没有性描写"——非 18+ 作品的 `p_E` 会塌到 0，
argmax 默认落到 S（实测这些作品的均值 `g_S = 0.751`）。

完整公式、常数与判定阈值见 **[`docs/SME_CALC.md`](docs/SME_CALC.md)**。

## 两个口径

| 口径 | 年份项 | 用途 |
|---|---|---|
| `v1_linear` | 三轴都用线性 `first_release_year` | 基线条口径；`artifacts/` 的数字来自这个变体 |
| **`v2_hybrid`（推荐）** | **只有 M 轴去掉年份项** | 新分析 |

`bg_fei_moe` 是 2010 年代才成型的评价词，2005 年前几乎无正例（≤2004 全匹配域只有 6 个）。
年份项因此学到的是"标签可得性"，却对有内容的早期作品是净负贡献，把 ≤1994 的 `p_M` 封在 0.086。
去掉后天花板升到 0.201，而"同内容、只改年份"的曲线被拉平：

| 年份 | 1992 | 1998 | 2006 | 2015 | 2020 |
|---|---:|---:|---:|---:|---:|
| `v1` `p_M` | 0.091 | 0.106 | 0.129 | 0.161 | 0.182 |
| `v2` `p_M` | 0.163 | 0.163 | 0.163 | 0.163 | 0.163 |

**不要把"删年份"套到 E/S 上**：年份项也在替 E 压低、替 S 抬高，整轴删掉会把 18+ 作品的
S 主导从 7,373 砍到 3,758。只改 M。

## 用法

```bash
pip install -e .          # 或 pip install numpy pandas

# 1) 特征表（见下一节）；已有就直接跳过
python scripts/build_bangumi_map.py --vndb data/vndb.duckdb --bangumi data/galgame.duckdb \
    --subject-jsonlines data/subject.jsonlines --out data
python scripts/build_vn_dataset.py  --vndb data/vndb.duckdb --bangumi data/galgame.duckdb --out data

# 2) 打分
python -m sme.cli fit --features data/vn_features.csv --out out --variants v2_hybrid

# 复现 v1 与全部四个年份修正实验（约 35 s）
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
| VNDB 全库 | <https://vndb.org/d14> 的官方 dump → 转成 DuckDB |
| Bangumi Galgame 条目 / 标签 | <https://github.com/bangumi/Archive>（每周 dump）→ `galgame.duckdb` + `subject.jsonlines` |

两个 build 脚本要求 DuckDB 里有这些表。VNDB 侧：`vn, vn_titles, vn_release_bounds,
tag_vn_agg, tag_closure, releases, releases_vn, releases_platforms, vn_length_votes,
chars, chars_vns, chars_traits, traits`；Bangumi 侧：`galgame_subject (id, name, vndb_id, tags)`、
`galgame_tag (subject_id, tag)`。dump → DuckDB 的转换不在本仓库（依赖各站 dump 的格式与版本）。

**`vn_features.csv` 的必需列**（一行一部 VN）：

| 组 | 列 |
|---|---|
| id | `vid` |
| 标签证据 | 42 个 `c_<tag>`（净正票置信度 `min(1, upvotes/3)`）+ 42 个 `f_<tag>`（硬指示），列表见 `scripts/build_vn_dataset.py: TAG_DEFS` |
| 热度 | `c_votecount`, `c_rating`（原表就这么命名，会被当成 `c_*` 一起入模） |
| 发行 | `has18`, `has_non18`, `all_ages`, `rel_unknown`, `has_console`（`has18` 缺失留空） |
| 内容 | `sexual_share`, `n_chars`, `n_female_main`, `n_tags_pos`, `medlen`（缺失由模型填中位） |
| 时间 | `first_release_year` |
| 监督 | `bg_matched`, `bg_n_tags`, `bg_nukige`, `bg_story_family`, `bg_fei_moe`, `bg_allages` |

设计矩阵 = 44 个 `c_*` + 30 个 `f_*` + 2 个时长列 + 10 个数值列 = **86 维**。
`artifacts/` 是在 67,682 部 VN 的特征表上跑出来的。换新 dump 后 VN 数会变（实测 68,595 部时
AUC 与天花板只差 ±0.005），所以数字对 dump 版本不敏感，但**行数会变**。

## 分发现状

- `data/`、`out/` 不进版本库：特征表 35 MB、分数表 7–11 MB，留在 git 历史里只会膨胀，
  且逐作品的 18+ 分类结果不适合作为公开列表传播。
- `artifacts/` 只有 4 个汇总表（每个几 KB），够核对结果，不含任何单部作品的信息。
- 要"一键复现数字"，把 `vn_features.csv` 挂成 Release 资产或 Zenodo DOI，不要塞进 git。

## 已知偏差（引用结论前必读）

1. **匹配域只有 6%**：能映射到 Bangumi 的 3,874 / 67,682 部明显更热门、更偏 2010 年代，全库分数是外推。
2. **top-11 截断**：Bangumi 每个条目最多 11 个 tag，"无标签"不等于"没有这个内容"；正例 71–93% 落在截断条目。
3. **M 是窄口径**：`bg_fei_moe` 不等于全部萌系；2005 年前几乎没有定义域，早期只读 `pr_M`。
4. **S 是宽混合标签**：含泣系 / 郁 / 燃 / 悬疑 / 科幻；它测"剧情密度"不是"非拔作"
   （`euphoria` 同时 `p_S=0.998`、`p_E=0.465`）。
5. **"全年龄"不是题材轴**：`bg_allages` 在该域内基本等价于 `has18==0`，已从题材判定中移除。

## 目录

```
src/sme/core.py        86 维设计矩阵、IRLS logistic、Platt、基率对齐、AUC
src/sme/cli.py         五个变体、g_* 份额、年代内百分位、诊断输出
scripts/               dump -> 映射 -> 特征表
docs/SME_CALC.md       计算规范（中文）
artifacts/             参考产物：metrics / ceiling / era_profile / dose_response
tests/test_core.py     不依赖数据的自检：python tests/test_core.py
```

## 许可

代码 MIT。数据来自 [VNDB](https://vndb.org/d14) 与 [Bangumi Archive](https://github.com/bangumi/Archive)，
不随本仓库分发；使用前请自行确认两站条款。本仓库涉及 18+ 作品的分类，请自行判断使用场景。
