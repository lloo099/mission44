# mission717 · 前沿科学

[首页](https://lloo099.github.io/mission717/)把专题实验、研究通讯和原有的 RL on NPU 资料库放在一起。可直接打开 [研究看板](https://lloo099.github.io/mission717/research.html)。旧的 `#blog/…` 等链接仍可用。

- [黑洞成像](m87.html) 用合成亮环演示最长投影基线和采样覆盖如何影响重建结果。
- [沙箱负载](sandboxes.html) 比较错峰与同步执行的平均和峰值需求。
- [集合预报](weather.html) 用 50 个教学样本解释事件频率。

这里使用静态 HTML、CSS 和原生 JavaScript。实验模型在 `js/experiments.js`，界面在 `js/labs.js`。首页从 `data/blog.json` 读取通讯目录，书签仅保存在本机浏览器中。封面与缩略图是 AI 生成的插画，实验图由代码根据参数绘制。实测数据、假设条件和论文入口见各专题。

运行 `node --test scripts/test-*.mjs` 可检查实验计算、旧链接和研究库功能。

导航与配色由 `css/site.css` 和 `js/frontier.js` 统一管理，深浅色偏好随浏览器保存。`css/styles.css` 管理研究库，`reads/read.css` 管理独立精读页。

## 学习地图

[学习地图](learn.html) 收录 6 个主题、18 节互动短课和 36 个中英文术语。用 `learn.html#lesson/dot` 分享单节课，或用 `learn.html#terms/dot-0` 分享术语。全站搜索支持 ⌘/Ctrl + K。

课程、提示和测验在 `js/study-data.mjs`，教学实验在 `js/study-labs.mjs`，界面在 `js/study.mjs`。模型使用合成图像、模拟样本或假设参数。答对测验后，`js/study-progress.mjs` 按课程 ID 在当前浏览器记录完成状态。首页会继续上次未完成的课，或带你到下一节。新增课程时请保留已有 ID，避免影响分享链接和进度。

## 芯片架构实验室

[3D 架构演示](https://lloo099.github.io/mission717/research.html#arch) 覆盖图谱中的全部条目。点击左上角型号，可按厂商、型号或部件查找。拖动旋转，双指捏合缩放，双指或 Shift 加拖动平移。也可聚焦画布后用方向键旋转、加减键缩放、Home 键复位。点击部件或标签可查看说明和相关步骤。选择「分层」拉开堆叠的部件。

模型依照公开资料解释逻辑数据流。部件数、布局、连线和动画速度均为示意。矩阵算例使用 2 × 2 输入，显存实验使用假设的 GiB 数值。

[架构图谱](https://lloo099.github.io/mission717/research.html#arch/compare/davinci/h100) 的数据来自 `data/architectures.json`。新增条目时使用稳定的英文短 ID，记录公开或文献年份、资料链接和产品阶段，并核对计算、存储、互连和应用分析。

在 `js/scenes/` 下用同一 ID 描述部件、位置和步骤。`js/chip-paths.mjs` 组装模型并保留原有演示和链接，`js/chip-diagram.mjs` 负责三维投影、拾取和动画。可用 `#arch/h20` 分享模型、`#arch/ascend-910c/2` 分享单步、`#arch/compare/h100/mi300x` 分享对比。本地请使用 HTTP 服务器。运行 `node --test scripts/test-architecture.mjs` 检查条目、来源、数据路径和视角。

## RL-on-NPU Research Dashboard


A lightweight, zero-build **research dashboard** for tracking the intersection of
four fast-moving fronts, so you can pick a concrete project to work on:

1. **Reinforcement Learning for LLMs** — GRPO/RLVR and successors, agentic RL, agent harnesses and evaluation methodology, training frameworks (verl / slime / prime-rl / MindSpeed-RL / open-instruct).
2. **Ascend / NPU ecosystem** — hardware (910B/910C/950), CANN, MindSpeed, vLLM-Ascend, HiF8/HiF4 numerics, and the state of RL-on-Ascend.
3. **LLM modeling advances** — MoE, attention routes (sparse / linear / hybrid), native multimodality, long context, low-bit training.
4. **The open-model ecosystem** — from fully-open (OLMo model flow) to weights-only releases, with provenance discipline throughout.

Content: **51 in-depth dispatches + an architecture survey** (Blog tab, connected by an
interactive 知识地图 / knowledge map), **250+ curated data cards** across four domain tabs,
a synthesized **Project Ideas** section with impact / difficulty / novelty ratings, a **Live
Papers** feed pulled daily from arXiv, and per-post **share snapshot pages** (`p/<id>.html`)
with dedicated OG cards for link previews and search indexing.

## Quick start

It's plain HTML/CSS/JS — no build step.

```bash
# from the repo root, serve the folder (any static server works):
python3 -m http.server 8080
# then open http://localhost:8080
```

> Open `index.html` via `http://` (not `file://`) so the browser can `fetch()` the JSON data files.

## Refreshing the Live Papers feed

The browser can't fetch arXiv directly (no CORS headers), so use the included script:

```bash
python3 scripts/fetch_arxiv.py --max 15
```

This writes `data/feed.json` = **curated highlights** (`data/feed_pinned.json`, always kept,
with hand-written summaries / official links / Ascend-readiness badges) **+ fresh arXiv papers**
(deduped, tagged `auto`). No third-party packages required (standard library only).

- To curate the feed, edit **`data/feed_pinned.json`** — never edit `data/feed.json` by hand
  (it is regenerated).
- A GitHub Actions workflow (`.github/workflows/refresh-feed.yml`) runs this **daily** and commits
  `data/feed.json` if it changed; you can also trigger it manually from the Actions tab.

### Ascend-readiness badges

Any card (in `modeling.json`, `feed_pinned.json`, etc.) may carry an `"ascend"` field rendered as
a badge and a filter chip: `"ready"` ✅, `"partial"` ⚠️, or `"none"` ❌. Add an optional
`"ascendNote"` for the hover tooltip.

## Project layout

```
index.html            # frontier science home
research.html         # the dashboard shell
css/styles.css        # dark theme
js/app.js             # data loading, tabs, search, filters, rendering
data/
  rl.json             # RL-for-LLMs entries (curated)
  ascend.json         # Ascend/NPU entries (curated)
  modeling.json       # LLM modeling entries (curated)
  ideas.json          # project ideas (synthesized)
  feed_pinned.json    # Live Papers — curated highlights (edit this)
  feed.json           # Live Papers — generated: pinned + fresh arXiv (do not hand-edit)
  agentic.json        # Agentic RL entries + trends (curated)
  compare.json        # Overview frontier-model comparison table
  blog.json           # blog index (40 dispatches + survey)
  blog-map.mmd        # knowledge-map mermaid source (Blog tab)
docs/
  blog/dispatch-*.md  # the dispatches (mermaid diagrams render natively)
  2026-h1-architecture-survey.md
p/<id>.html           # per-post static share snapshots (generated)
assets/og/<id>.png    # per-post OG share cards (generated)
sitemap.xml           # generated; lists homepage + snapshots
tools/validate_mermaid.mjs      # CI-grade mermaid syntax check for all posts
scripts/fetch_arxiv.py          # Live Papers refresh
scripts/build-share-pages.mjs   # regenerate OG cards + snapshots + sitemap
.github/workflows/    # daily feed refresh · agentic refresh · share-page rebuild · CI
```

New dispatch checklist: drop the markdown in `docs/blog/`, prepend an entry in `data/blog.json`,
add the post to the knowledge map (`data/blog-map.mmd` + `MAP_CLUSTERS` in `js/app.js`), run
`node tools/validate_mermaid.mjs docs/blog/<file>.md` and `node scripts/build-share-pages.mjs`.

## Editing content

Each curated `data/*.json` file has the shape:

```json
{
  "updated": "2026-06-15",
  "items": [
    {
      "title": "DeepSeek-R1",
      "org": "DeepSeek-AI",
      "year": "2025-01",
      "category": "model",
      "innovation": "Pure-RL reasoning training (GRPO) with verifiable rewards",
      "summary": "Two sentences of context…",
      "url": "https://arxiv.org/abs/2501.12948",
      "tags": ["reasoning", "GRPO", "open-weights"]
    }
  ]
}
```

Optional per-item fields the dashboard understands:

- `confidence` — one of `confirmed` / `secondary` / `self-reported` (rendered as a 确证/二手/自报 badge).
- `ascend` — `ready` / `partial` / `none` (Ascend-readiness badge) with optional `ascendNote`.
- `analysis` — a deeper write-up (marked ★ analyzed; counts toward the ledger).
- `source` / `verified` — provenance shown on each card as `source: arXiv · verified 2026-06-23`.
  If `source` is omitted it is inferred from the URL host; if `verified` is omitted the file's
  top-level `updated` date is used.

`ideas.json` entries additionally use `pitch`, `impact`/`difficulty`/`novelty` (0–5), `why`,
a `steps` array, and — to keep ideas executable — **`minimumExperiment`** (the smallest run that
tests the thesis) and **`successMetric`** (how you know it worked).

To add an entry, append an object to the relevant `items` array — the dashboard picks up
new `category`/`tags` values automatically as filter chips.

## Data quality & provenance

The **Overview → Data Quality Ledger** summarizes the catalog (RL · Ascend · Modeling) on four
axes (hover any cell for its definition):

- **Primary sources** — % whose source host is primary/official (arXiv · HuggingFace · GitHub ·
  official docs/vendor pages) rather than media/aggregator.
- **Confidence labelled** — % carrying a credibility label, with the `confirmed / secondary /
  self-reported` breakdown. (Labels are auto-assigned by source type: primary host → confirmed,
  media → secondary, a 2026 vendor model-report → self-reported.)
- **Ascend readiness** — % of **model cards** (not algorithm/framework papers) with an explicit
  `ready / partial / none` Ascend call.
- **Deep analysis** — % with a ▸ analysis paragraph beyond the one-line summary.

Every card also shows a `source: … · verified …` line so the provenance of each claim is visible
inline. Benchmark numbers for unreleased/early models are labelled **provisional**.

### Training-curve provenance

`data/curves.json` carries a top-level `synthetic` flag and a per-experiment `meta` block
(`model`, `dataset`, `hardware`, `framework`, `precision`, `seed`, `synthetic`). The **Training
Curves** tab renders this as an experiment-metadata panel with a clear **synthetic-demo vs
real-logs** banner. Generate curves with:

```bash
# synthetic demo (no run needed) — clearly flagged as synthetic in the UI
python3 ascend-rl-bench/tools/logs_to_dashboard.py --synthetic

# real run — hardware/framework come from the captured env record, not from memory
python3 ascend-rl-bench/tools/logs_to_dashboard.py \
  --log logs/run/train.log --env logs/run/env.json \
  --name qwen0.5b_gsm8k_grpo --device npu \
  --model Qwen2.5-0.5B-Instruct --dataset GSM8K --precision bf16 --seed 42
```

`env.json` is written by `ascend-rl-bench/env/check_env.py --json` (and automatically by
`train/run_grpo.sh`): real device names, CANN / torch_npu / vLLM versions, repo commit.
A run marked non-synthetic must also carry a `source` block (log path, **log sha256**, step
count) or `validate_data.py` rejects it, and the **Training Curves** tab stays hidden until
at least one measured run exists. Full protocol: **[`ascend-rl-bench/RUNBOOK.md`](ascend-rl-bench/RUNBOOK.md)**.

## Local validation

Before committing, run the same checks CI runs:

```bash
node --check js/*.js                         # JS syntax
python3 -m py_compile scripts/*.py           # Python syntax
python3 scripts/validate_data.py             # data + curve-metadata schema
git diff --check                             # whitespace/conflict markers
```

`validate_data.py` checks item titles/URLs/confidence values **and** that every
`curves.json` experiment carries a complete `meta` block — so missing curve provenance fails CI.
Accessibility: tabs use a standard `tablist`/`tab`/`tabpanel` pattern (arrow-key navigation,
`aria-selected`), and inactive panels are truly `hidden` so screen readers and automation don't
read offscreen content.

## Updating the Agentic RL section

The **Agentic RL** tab is driven by `data/agentic.json` and is meant to be refreshed
periodically (industry-first, plus academia). The file has two arrays:

```jsonc
{
  "updated": "2026-06-25",
  "trends": [
    { "title": "短标题", "body": "一段趋势分析" }   // 4–6 条,渲染成顶部 Trends 块
  ],
  "items": [
    {
      "title": "…", "org": "…", "year": "2026-06",
      "category": "infrastructure | framework | algorithm | product | trend",
      "track": "industry" | "academic",              // 决定卡片上的 工业界/学术 徽标
      "innovation": "可选一句话亮点",
      "summary": "2–3 句",
      "url": "https://…",                             // 一手优先(arXiv/官方/GitHub)
      "tags": ["industry"|"academic", "…"],          // 把 track 也放进 tags 以便筛选
      "confidence": "confirmed | secondary | self-reported"
    }
  ]
}
```

Refresh playbook (every ~1–2 weeks, or when something notable ships):

1. **Academic candidates auto-surface** in the **Live Papers** tab — `scripts/fetch_arxiv.py`
   already scans `agentic-rl` queries daily. Skim there for new arXiv work.
2. **Industry**: check frontier labs/startups (Prime Intellect, Cursor, Moonshot, Anthropic,
   NVIDIA, etc.) and infra news; prefer official/primary URLs.
3. Add/curate `trends` (the analysis) and `items`; bump `"updated"`.
4. Validate and bump the asset cache version, then commit:
   ```bash
   python3 scripts/validate_data.py && node --check js/*.js
   # bump ?v=… in index.html so browsers reload
   ```

## Notes

- Content is **hand-curated from primary sources** (arXiv, official repos/blogs) and is a
  point-in-time snapshot — always verify against the linked source before citing.
- Many Ascend repositories live on **gitee.com / gitcode**, not GitHub.
