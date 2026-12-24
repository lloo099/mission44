/* RL-on-NPU Research Dashboard — vanilla JS, no build step. */

const DATA_SOURCES = {
  rl: "data/rl.json",
  ascend: "data/ascend.json",
  modeling: "data/modeling.json",
  agentic: "data/agentic.json",
  ideas: "data/ideas.json",
  live: "data/feed.json",
};

const store = {}; // key -> array of entries
const storeUpdated = {}; // key -> ISO date string (from each file's "updated")
const storeMeta = {};    // key -> that file's top-level payload (for stale/checked flags)
const activeFilters = {}; // key -> Set of active tags
const dataStatus = {};
const DATA_LABELS = { rl: "RL", ascend: "Ascend / NPU", modeling: "LLM Modeling", agentic: "Agentic RL", ideas: "Project Ideas", live: "Live Papers" };
let searchTerm = "";
let agenticTrends = []; // {title, body} blurbs for the Agentic RL section

/* defaults for dynamic <title> / meta description (restored on the blog index) */
const DEFAULT_TITLE = document.title;
const metaDesc = document.querySelector('meta[name="description"]');
const DEFAULT_DESC = metaDesc ? metaDesc.content : "";

/* ---------- data loading ---------- */
async function loadJSON(url, { timeoutMs = 10000, attempts = 2 } = {}) {
  const revision = ["data/compare.json", "data/modeling.json"].includes(url) ? "20261224-models1" : "20261113-loadfix";
  const versioned = url + (url.includes("?") ? "&" : "?") + "v=" + revision;
  for (let attempt = 0; attempt < attempts; attempt++) {
    const controller = new AbortController();
    let timer;
    try {
      // Bound both the request and body parsing; one stalled file must not block the dashboard.
      return await Promise.race([
        fetch(versioned, { cache: "no-cache", signal: controller.signal }).then((res) => {
          if (!res.ok) throw new Error(res.status);
          return res.json();
        }),
        new Promise((_, reject) => {
          timer = setTimeout(() => { controller.abort(); reject(new Error("Data request timed out")); }, timeoutMs);
        }),
      ]);
    } catch (e) {
      if (attempt === attempts - 1) console.warn("Failed to load", url, e);
    } finally {
      clearTimeout(timer);
    }
  }
  return null;
}

async function init() {
  window.__dashboardStarted = true;
  const keys = Object.keys(DATA_SOURCES);
  keys.forEach((k) => {
    store[k] = [];
    storeUpdated[k] = "";
    storeMeta[k] = null;
    dataStatus[k] = "loading";
    activeFilters[k] = new Set();
  });
  // Navigation and independent panels are usable before any dataset completes.
  wireTheme();
  wireTabs();
  wireSearch();
  wireLive();
  wireCurves();
  wireCompare();
  wireBlog();
  wireMermaidLightbox();
  wireTabsScrollHint();
  wireShareButtons();
  refreshDataViews();
  document.getElementById("data-retry").addEventListener("click", () => {
    keys.filter((key) => dataStatus[key] === "error").forEach((key) => loadDomainData(key));
  });
  await Promise.all(keys.map((key) => loadDomainData(key)));
}

async function loadDomainData(key) {
  dataStatus[key] = "loading";
  renderPanel(key);
  renderDataStatus();
  const payload = await loadJSON(DATA_SOURCES[key]);
  const items = Array.isArray(payload) ? payload : payload && payload.items;
  if (Array.isArray(items)) {
    store[key] = items;
    storeUpdated[key] = payload.updated ? String(payload.updated).slice(0, 10) : "";
    storeMeta[key] = payload;
    if (key === "agentic") agenticTrends = payload.trends || [];
    dataStatus[key] = "ready";
  } else {
    dataStatus[key] = "error";
  }
  refreshDataViews();
}

function renderDataStatus() {
  const keys = Object.keys(DATA_SOURCES);
  const failed = keys.filter((k) => dataStatus[k] === "error");
  const pending = keys.filter((k) => dataStatus[k] === "loading");
  const banner = document.getElementById("data-load-status");
  banner.hidden = !failed.length && !pending.length;
  document.getElementById("data-retry").hidden = !failed.length;
  document.getElementById("data-load-message").textContent = failed.length
    ? `部分数据未加载：${failed.map((k) => DATA_LABELS[k]).join("、")}。已加载内容仍可浏览。${pending.length ? "其他栏目仍在加载。" : ""}`
    : `正在加载数据：${keys.length - pending.length} / ${keys.length} 个栏目已就绪。`;
}

function refreshDataViews() {
  buildStats();
  buildLedger();
  renderAgenticTrends();
  Object.keys(DATA_SOURCES).forEach(renderPanel);
  buildFilterbars();
  wireTimeline();
  renderFeedStatus(document.getElementById("live-status"));
  updateTabCounts();
  setLastUpdated();
  renderDataStatus();
}

/* copy a per-post share link (static snapshot page in /p/ with its own og card).
   Falls back to the SPA hash URL when running on a non-published origin. */
function wireShareButtons() {
  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".share-btn");
    if (!btn) return;
    const id = btn.dataset.share;
    const onPages = location.hostname.endsWith("github.io");
    const url = onPages
      ? location.origin + location.pathname.replace(/index\.html$/, "").replace(/\/$/, "") + "/p/" + id + ".html"
      : location.origin + location.pathname + "#blog/" + id;
    const done = () => { const t = btn.textContent; btn.textContent = "✓ 已复制"; setTimeout(() => { btn.textContent = t; }, 1600); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url).then(done).catch(() => { window.prompt("复制链接:", url); });
    else window.prompt("复制链接:", url);
  });
}

/* Site-wide appearance control, with diagram rendering owned by the library. */
function wireTheme() {
  document.addEventListener("mission-theme", () => window.__reRenderMermaid?.());
}

/* render any .mermaid diagrams inside a scope once mermaid.js is ready (it loads async).
   The vendor bundle is ~3.5MB: on slow networks it can take well over 5s, so we wait
   patiently (with a visible "loading" placeholder), fall back only on real script failure
   or a long timeout, and recover automatically via the 'mermaid-ready' event. */
function mermaidFallback(nodes) {
  nodes.forEach((n) => {
    n.setAttribute("data-processed", "fallback");
    n.classList.remove("mermaid-waiting");
    n.classList.add("mermaid-failed");
    n.innerHTML = '<details class="mermaid-fallback"><summary>⚠️ 图渲染引擎加载失败 — 点开查看图源码(刷新页面可重试)</summary><pre>'
      + escapeHtml(n.dataset.src || "") + "</pre></details>";
  });
}
function renderMermaidIn(scope, tries) {
  const nodes = scope.querySelectorAll(".mermaid:not([data-processed])");
  if (!nodes.length) return;
  nodes.forEach((n) => { if (!n.dataset.src) n.dataset.src = n.textContent; }); // keep the diagram source for re-render / fallback
  if (!window.mermaid) {
    const t = tries || 0;
    if (window.__mermaidFailed) { mermaidFallback(nodes); return; }   // script 404/failed — no point waiting
    if (t === 3) nodes.forEach((n) => {                                // after ~1s, swap raw source for a friendly placeholder
      n.classList.add("mermaid-waiting");
      n.textContent = "⏳ 图渲染引擎加载中…(约 1MB,首次访问或网络较慢时需几秒)";
    });
    if (t < 120) { setTimeout(() => renderMermaidIn(scope, t + 1), 300); return; }  // wait up to ~36s
    mermaidFallback(nodes);                                            // long timeout — degrade, recoverable via mermaid-ready
    return;
  }
  nodes.forEach((n) => {                                               // restore source if we showed the waiting placeholder
    if (n.classList.contains("mermaid-waiting")) { n.classList.remove("mermaid-waiting"); n.textContent = n.dataset.src; }
  });
  try { window.mermaid.run({ nodes }); } catch (e) { console.warn("mermaid", e); }
}

/* when the (slow) vendor script finally arrives, revive placeholders AND any fallback blocks */
document.addEventListener("mermaid-ready", () => {
  document.querySelectorAll('.mermaid[data-processed="fallback"], .mermaid.mermaid-waiting').forEach((n) => {
    if (!n.dataset.src) return;
    n.removeAttribute("data-processed");
    n.classList.remove("mermaid-failed", "mermaid-waiting");
    n.textContent = n.dataset.src;
  });
  const post = document.getElementById("blog-post");
  if (post && !post.hidden) renderMermaidIn(post);
});
document.addEventListener("mermaid-failed", () => {
  document.querySelectorAll(".mermaid:not([data-processed])").forEach((n) => { if (!n.dataset.src) n.dataset.src = n.textContent; });
  mermaidFallback(document.querySelectorAll(".mermaid:not([data-processed])"));
});

/* B. re-render all mermaid diagrams after a theme switch (called from wireTheme) */
window.__reRenderMermaid = function () {
  if (window.__initMermaid) window.__initMermaid();
  document.querySelectorAll(".mermaid[data-processed]").forEach((n) => {
    if (!n.dataset.src) return;
    n.removeAttribute("data-processed");
    n.classList.remove("mermaid-failed");
    n.textContent = n.dataset.src;
  });
  const post = document.getElementById("blog-post");
  if (post && !post.hidden) renderMermaidIn(post);
};

/* ---------- blog / dispatch (markdown posts, unipat-style index) ---------- */
async function wireBlog() {
  const idx = document.getElementById("blog-index");
  const post = document.getElementById("blog-post");
  if (!idx || !post) return;
  const head = document.querySelector("#blog .panel-head"); // section intro — hidden while reading a post
  let posts = [];
  try {
    const payload = await loadJSON("data/blog.json");
    if (!payload || !Array.isArray(payload.posts)) throw new Error("数据请求失败，请重新加载页面");
    posts = payload.posts;
  } catch (e) {
    idx.innerHTML = `<div class="empty">Couldn't load blog index (${escapeHtml(String(e.message || e))}).</div>`;
    return;
  }

  // expose posts + matcher so the global search (updateTabCounts) can count blog hits
  window.__blogPosts = posts;
  const overviewCount = document.getElementById("overview-dispatch-count");
  if (overviewCount) {
    const dispatches = posts.filter((p) => /^dispatch-\d+/.test(p.id || "")).length;
    const surveys = posts.length - dispatches;
    overviewCount.textContent = ` ${dispatches} 篇专题和 ${surveys} 篇综述`;
  }
  function blogMatches(p) {
    return !searchTerm || (p.title + " " + (p.subtitle || "") + " " + (p.tags || []).join(" ")).toLowerCase().includes(searchTerm);
  }
  window.__blogMatches = blogMatches;

  // knowledge map: collapsible overview diagram + per-cluster jump chips, above the index.
  // Diagram source lives in data/blog-map.mmd and renders through the shared mermaid pipeline
  // (placeholder / fallback / theme re-render all come for free). Rendered lazily on first open.
  const MAP_CLUSTERS = [
    ["系统与综述", ["survey-2026-h1-architecture", "dispatch-02-rollout-bottleneck", "dispatch-08-agentic-rl", "dispatch-10-radixattention", "dispatch-11-vllm-vs-sglang", "dispatch-23-agentic-rl-problem-map", "dispatch-25-efficiency-aware-agent-rl", "dispatch-26-inference-efficiency-map", "dispatch-27-low-bit-training", "dispatch-35-frontier-scan", "dispatch-36-frontier-mechanisms", "dispatch-37-rsi-continual-learning", "dispatch-38-distillation-vs-rl", "dispatch-39-gpt6-fable51", "dispatch-40-gpt6-benchmarks", "dispatch-43-self-evolving-agents", "dispatch-44-industry-self-evolution", "dispatch-45-ad-vla-l4", "dispatch-50-agent-rsi", "dispatch-51-hardware-aware-mobile-agents", "dispatch-52-on-device-computer-use"]],
    ["模型与架构", ["dispatch-01-seed-2-1", "dispatch-04-minimax-msa", "dispatch-05-deepseek-v4", "dispatch-42-deepseek-v41-flash", "dispatch-06-glm-5-2", "dispatch-07-mimo-v2-5", "dispatch-15-dspark", "dispatch-16-deepseek-v4-agent", "dispatch-21-longcat-2", "dispatch-24-kimi-k3", "dispatch-28-native-multimodal", "dispatch-34-glm-5-3"]],
    ["SWE 与训练数据", ["dispatch-12-swe-agents", "dispatch-14-scaleswe", "dispatch-17-denovoswe", "dispatch-30-agent-eval"]],
    ["RL 框架", ["dispatch-09-radixark-miles", "dispatch-18-prime-rl-vs-skyrl", "dispatch-19-slime", "dispatch-22-deepswe-rllm", "dispatch-29-deepseek-harness", "dispatch-31-olmo3", "dispatch-32-mindspeed-rl", "dispatch-33-verl", "dispatch-41-prime-agent", "dispatch-46-dsec-mimo-rl-infra"]],
    ["昇腾落地", ["dispatch-03-ascend-950", "dispatch-13-swe-rl-on-ascend", "dispatch-20-openpangu", "dispatch-47-910b-async-rl"]],
  ];
  const mapEl = document.createElement("details");
  mapEl.className = "blog-map";
  const byId = {};
  posts.forEach((p) => { byId[p.id] = p; });
  const chipLabel = (id) => {
    const m = id.match(/^dispatch-(\d+)/);
    return m ? "D" + m[1] : "综述";
  };
  const newest = new Set(posts.slice(0, 3).map((p) => p.id)); // highlight the 3 latest posts
  mapEl.innerHTML = '<summary>知识地图 · ' + posts.length + ' 篇文章的主题与阅读路径</summary>'
    + '<div class="blog-map-diagram"><div class="mermaid"></div></div>'
    + '<div class="blog-map-chips">' + MAP_CLUSTERS.map(([name, ids]) =>
      '<div class="map-cluster"><span class="map-cluster-name">' + escapeHtml(name) + "</span>"
      + ids.filter((id) => byId[id]).map((id) =>
        '<a class="map-chip' + (newest.has(id) ? " map-chip-new" : "") + '" href="#blog/' + escapeAttr(id) + '" title="' + escapeAttr((byId[id] || {}).title || id) + '">' + chipLabel(id) + "</a>").join("")
      + "</div>").join("") + "</div>";
  idx.parentNode.insertBefore(mapEl, idx);
  let mapLoaded = false;
  mapEl.addEventListener("toggle", async () => {
    if (!mapEl.open || mapLoaded) return;
    mapLoaded = true;
    try {
      const res = await fetch("data/blog-map.mmd", { cache: "no-cache" });
      if (!res.ok) throw new Error(res.status);
      mapEl.querySelector(".mermaid").textContent = await res.text();
      renderMermaidIn(mapEl);
    } catch (e) {
      mapEl.querySelector(".blog-map-diagram").innerHTML = '<div class="empty">地图加载失败。</div>';
    }
  });

  function showIndex() {
    post.hidden = true; idx.hidden = false; mapEl.hidden = false;
    if (head) head.hidden = false;
    document.title = DEFAULT_TITLE;
    if (metaDesc) metaDesc.content = DEFAULT_DESC;
    if (!posts.length) { idx.innerHTML = `<div class="empty">No posts yet.</div>`; return; }
    const visible = posts.filter(blogMatches);
    if (!visible.length) {
      idx.innerHTML = '<div class="empty">没有匹配 "' + escapeHtml(searchTerm) + '" 的 Dispatch。</div>';
      return;
    }
    // <article> rather than a wrapping <a>: the read-page link must be separately
    // reachable, and an <a> inside an <a> is invalid. The title link is stretched
    // over the card in CSS so the whole card stays clickable.
    idx.innerHTML = visible.map((p) => `<article class="blog-card">
      <div class="blog-card-date">${escapeHtml(p.date || "")}</div>
      <h3><a class="blog-card-title" href="#blog/${escapeAttr(p.id)}">${escapeHtml(p.title)}</a></h3>
      <p>${escapeHtml(clampText(plainText(p.subtitle), 110))}</p>
      <div class="blog-card-foot">
        <div class="blog-card-tags">${(p.tags || []).map((t) => `<span class="tag">${escapeHtml(t)}</span>`).join("")}</div>
        ${p.read ? `<a class="blog-card-read" href="${escapeAttr(p.read)}" title="独立精读页:逐节拆解与图解">精读版 →</a>` : ""}
      </div>
    </article>`).join("");
  }

  // re-render the blog index with the current search term (only when the index is visible)
  window.__refreshBlogIndex = () => { if (post.hidden) showIndex(); };

  async function openPost(id) {
    const p = posts.find((x) => x.id === id);
    if (!p) { showIndex(); return; }
    idx.hidden = true; post.hidden = false; mapEl.hidden = true;
    if (head) head.hidden = true;
    toTop();                       // jump up immediately, before the async fetch
    post.innerHTML = `<div class="empty">Loading…</div>`;
    try {
      const res = await fetch(p.file, { cache: "no-cache" });
      if (!res.ok) throw new Error(res.status);
      const md = await res.text();
      // estimated read time: CJK chars @380/min + latin words @220/min
      const cjk = (md.match(/[\u4e00-\u9fff]/g) || []).length;
      const words = (md.match(/[A-Za-z0-9]+/g) || []).length;
      const mins = Math.max(1, Math.round(cjk / 380 + words / 220));
      // prev/next: posts are sorted newest-first, so i-1 = newer, i+1 = older
      const i = posts.findIndex((x) => x.id === id);
      const newer = posts[i - 1], older = posts[i + 1];
      const postNav = '<div class="post-nav">'
        + (newer ? '<a class="prev" href="#blog/' + escapeAttr(newer.id) + '"><span class="pn-label">← 更新一篇</span><span class="pn-title">' + escapeHtml(newer.title) + "</span></a>" : "<span></span>")
        + (older ? '<a class="next" href="#blog/' + escapeAttr(older.id) + '"><span class="pn-label">更早一篇 →</span><span class="pn-title">' + escapeHtml(older.title) + "</span></a>" : "<span></span>")
        + "</div>";
      const readLink = p.read ? '<a class="read-link" href="' + escapeAttr(p.read) + '" title="独立长文精读页:逐点拆解、对照与原图解析">精读版</a>' : "";
      post.innerHTML = '<div class="blog-topline"><a class="blog-back" href="#blog">← 研究通讯</a>'
        + '<span class="topline-right">' + readLink + '<button class="share-btn" data-share="' + escapeAttr(p.id) + '" title="复制分享链接(带专属预览卡)">分享</button>'
        + '<span class="read-time">约 ' + mins + " 分钟读完</span></span></div>"
        + `<div class="prose blog-prose">${renderMarkdown(md)}</div>`
        + postNav
        + `<a class="blog-back foot" href="#blog">← 研究通讯</a>`;
      buildBlogLayout(post);
      if (id === "dispatch-50-agent-rsi" || id === "dispatch-51-hardware-aware-mobile-agents") {
        const prose = post.querySelector(".blog-prose");
        const diagrams = id === "dispatch-50-agent-rsi" ? import("./dispatch-50.mjs") : import("./dispatch-51.mjs");
        diagrams.then(({ mountDiagrams }) => mountDiagrams(prose))
          .catch(error => console.warn("Dispatch diagrams unavailable", error));
      }
      renderMermaidIn(post);
      document.title = p.title + " · mission717 研究通讯";
      if (metaDesc) metaDesc.content = clampText(plainText(p.subtitle), 200);
    } catch (e) {
      post.innerHTML = `<a class="blog-back" href="#blog">← 返回</a><div class="empty">Couldn't load post (${escapeHtml(String(e.message || e))}).</div>`;
    }
    toTop();                       // after content renders
    requestAnimationFrame(toTop);  // and once more after layout settles
  }
  function toTop() {
    try { window.scrollTo(0, 0); } catch (e) {}
    if (document.documentElement) document.documentElement.scrollTop = 0;
    if (document.body) document.body.scrollTop = 0;
  }

  function route() {
    const parts = location.hash.slice(1).split("/");
    if (parts[0] !== "blog") return;       // only react to our own tab
    if (parts[1]) openPost(parts[1]); else showIndex();
  }
  window.addEventListener("hashchange", route);
  wireTocSpy();
  showIndex();
  route();
}

/* wrap the rendered post in a grid layout and, when long enough, add a table of contents.
   TOC links must NOT touch location.hash (it drives tab/blog routing) — no href, scrollIntoView only. */
function buildBlogLayout(post) {
  const prose = post.querySelector(".blog-prose");
  if (!prose) return;
  const layout = document.createElement("div");
  layout.className = "blog-layout";
  const article = document.createElement("div");
  article.className = "blog-article";
  prose.parentNode.insertBefore(layout, prose);
  article.appendChild(prose);
  layout.appendChild(article);

  const heads = prose.querySelectorAll("h2, h3");
  heads.forEach((h, i) => { h.id = "sec-" + i; });
  if (heads.length < 3) return; // too short for a TOC — keep the layout only

  const toc = document.createElement("nav");
  toc.className = "blog-toc";
  toc.setAttribute("aria-label", "目录");
  toc.innerHTML = '<div class="toc-title">目录</div>' + [...heads].map((h, i) => {
    let t = h.textContent.trim();
    if (t.length > 44) t = t.slice(0, 44) + "…";
    // real href so the entry is focusable and Enter-activatable; the click
    // handler preventDefaults, so the SPA's #blog/<id> route is never clobbered.
    return '<a class="toc-link' + (h.tagName === "H3" ? " toc-h3" : "") + '" href="#sec-' + i +
      '" data-target="sec-' + i + '">' + escapeHtml(t) + "</a>";
  }).join("");
  toc.addEventListener("click", (e) => {
    const a = e.target.closest(".toc-link");
    if (!a) return;
    e.preventDefault();
    const el = document.getElementById(a.dataset.target);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    // move focus to the heading so keyboard and screen-reader users land there too
    el.setAttribute("tabindex", "-1");
    el.focus({ preventScroll: true });
  });
  layout.appendChild(toc);
}

/* highlight the TOC entry for the section currently in view (rAF-throttled, wired once) */
let tocSpyWired = false;
function wireTocSpy() {
  if (tocSpyWired) return;
  tocSpyWired = true;
  let ticking = false;
  window.addEventListener("scroll", () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      ticking = false;
      const post = document.getElementById("blog-post");
      if (!post || post.hidden) return;
      const heads = post.querySelectorAll('[id^="sec-"]');
      if (!heads.length) return;
      let cur = null;
      heads.forEach((h) => { if (h.getBoundingClientRect().top <= 150) cur = h; });
      post.querySelectorAll(".toc-link").forEach((a) => {
        a.classList.toggle("active", !!cur && a.dataset.target === cur.id);
      });
    });
  }, { passive: true });
}

/* click a rendered mermaid diagram → full-screen lightbox; click anywhere / Escape closes */
function wireMermaidLightbox() {
  document.addEventListener("click", (e) => {
    const open = document.getElementById("mermaid-lightbox");
    if (open) { open.remove(); return; } // any click while open closes it
    const node = e.target.closest('.blog-prose .mermaid[data-processed]:not(.mermaid-failed)');
    if (!node) return;
    const svg = node.querySelector("svg");
    if (!svg) return;
    const lb = document.createElement("div");
    lb.id = "mermaid-lightbox";
    const inner = document.createElement("div");
    inner.className = "lb-inner";
    const clone = svg.cloneNode(true);
    clone.removeAttribute("width");
    clone.removeAttribute("height"); // let CSS control sizing
    inner.appendChild(clone);
    const close = document.createElement("button");
    close.className = "lb-close";
    close.textContent = "✕";
    lb.appendChild(inner);
    lb.appendChild(close);
    document.body.appendChild(lb);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    const lb = document.getElementById("mermaid-lightbox");
    if (lb) lb.remove();
  });
}

/* A year or month without a more precise date sorts after dated entries in that period. */
function groupByEntryDate(items) {
  const rows = items.map((entry) => {
    const parts = String(entry.year || "").match(/\b(\d{4})(?:[-/](0[1-9]|1[0-2])(?:[-/](0[1-9]|[12]\d|3[01]))?)?\b/);
    return { entry, date: parts ? parts.slice(1).filter(Boolean).join("-") : "" };
  });
  rows.sort((a, b) => b.date.localeCompare(a.date));

  const groups = new Map();
  for (const row of rows) {
    const period = row.date.slice(0, 7);
    if (!groups.has(period)) groups.set(period, []);
    groups.get(period).push(row);
  }
  return groups;
}

/* ---------- timeline (aggregated from curated data) ---------- */
function wireTimeline() {
  const el = document.getElementById("timeline-body");
  if (!el) return;
  const domains = { rl: "RL", agentic: "Agentic RL", ascend: "Ascend", modeling: "Modeling" };
  const groups = groupByEntryDate(Object.keys(domains).flatMap((domain) =>
    (store[domain] || []).map((entry) => ({ ...entry, domain }))
  ));

  let html = "", count = 0;
  for (const [period, rows] of groups) {
    if (!period) continue;
    count += rows.length;
    html += `<h3 class="tl-month">${period}</h3>`;
    html += rows.map(({ entry: e, date }) => {
      const title = e.url
        ? `<a href="${escapeAttr(e.url)}" target="_blank" rel="noopener">${hl(e.title || "")}</a>`
        : hl(e.title || "");
      return `<div class="tl-item">
        ${date.length === 10 ? `<time class="tl-date" datetime="${date}">${date.slice(5)}</time>` : ""}
        <span class="tl-dom dom-${e.domain}">${domains[e.domain]}</span>
        <span class="tl-title">${title}</span>
        ${e.category ? `<span class="tl-cat">${escapeHtml(e.category)}</span>` : ""}
        ${confBadge(e)}${ascendBadge(e)}
        ${e.timelineSummary && e.summary ? `<p class="tl-summary">${escapeHtml(plainText(e.summary))}</p>` : ""}
      </div>`;
    }).join("");
  }
  const pending = Object.keys(domains).some((key) => dataStatus[key] === "loading");
  const failed = Object.keys(domains).some((key) => dataStatus[key] === "error");
  el.innerHTML = count ? `<div class="tl-count">${count} 条有日期的记录</div>${html}`
    : `<div class="empty">${pending ? "时间线数据加载中..." : failed ? "研究数据未加载，重试后将恢复时间线。" : "暂无有日期的记录。"}</div>`;
}

/* ---------- markdown renderer (no deps; used by the blog) ---------- */

/* Subtitles are written as markdown for the post body. Anywhere they are shown
   as plain text (index cards, <meta name="description">, share snapshots) the
   markup has to come off first, or readers see literal ** and ` characters. */
function plainText(md) {
  return String(md || "")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function clampText(s, n) {
  s = String(s || "");
  if (s.length <= n) return s;
  return s.slice(0, n).replace(/[\s,、;:·—-]+$/u, "") + "…";
}

function mdInline(s) {
  const SENT = "\u0000";
  s = escapeHtml(s).replace(/\\\*/g, SENT);
  s = s.replace(/`([^`]+)`/g, (m, a) => `<code>${a}</code>`);
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, "$1<em>$2</em>");
  // images before links — ![alt](src) must not fall through to the link rule
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, '<img src="$2" alt="$1" loading="lazy" />');
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s.split(SENT).join("*");
}

function renderMarkdown(md) {
  const lines = md.replace(/\r/g, "").split("\n");
  const out = [];
  const splitRow = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
  let i = 0;
  while (i < lines.length) {
    let l = lines[i];
    if (!l.trim()) { i++; continue; }

    // fenced code block ``` … ```  (```mermaid → rendered diagram; else monospace block)
    if (/^```/.test(l)) {
      const lang = l.replace(/^```/, "").trim().toLowerCase();
      const buf = [];
      i++;
      while (i < lines.length && !/^```/.test(lines[i])) { buf.push(lines[i]); i++; }
      i++; // skip closing fence
      const code = buf.join("\n");
      if (lang === "mermaid") {
        out.push(`<div class="mermaid">${code.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</div>`);
      } else {
        out.push(`<pre class="codeblock"><code>${escapeHtml(code)}</code></pre>`);
      }
      continue;
    }

    // heading
    let m = l.match(/^(#{1,6})\s+(.*)$/);
    if (m) { const n = m[1].length; out.push(`<h${n}>${mdInline(m[2])}</h${n}>`); i++; continue; }

    // horizontal rule (dashes only, no pipe → not a table separator)
    if (/^-{3,}\s*$/.test(l)) { out.push("<hr>"); i++; continue; }

    // table: a row with | followed by a |---| separator
    if (l.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:|-]*-[\s:|-]*\|/.test(lines[i + 1]) && lines[i + 1].includes("-")) {
      const head = splitRow(l);
      i += 2; // skip header + separator
      const body = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) { body.push(splitRow(lines[i])); i++; }
      const th = head.map((c) => `<th>${mdInline(c)}</th>`).join("");
      const rows = body.map((r) => `<tr>${r.map((c) => `<td>${mdInline(c)}</td>`).join("")}</tr>`).join("");
      out.push(`<div class="prose-tablewrap"><table>${`<tr>${th}</tr>`}${rows}</table></div>`);
      continue;
    }

    // blockquote
    if (/^>\s?/.test(l)) {
      const buf = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) { buf.push(lines[i].replace(/^>\s?/, "")); i++; }
      const paras = buf.join("\n").split(/\n{2,}/).map((p) => `<p>${mdInline(p.replace(/\n/g, " "))}</p>`).join("");
      out.push(`<blockquote>${paras}</blockquote>`);
      continue;
    }

    // unordered list
    if (/^[-*]\s+/.test(l)) {
      const items = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i])) { items.push(`<li>${mdInline(lines[i].replace(/^[-*]\s+/, ""))}</li>`); i++; }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // ordered list
    if (/^\d+\.\s+/.test(l)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) { items.push(`<li>${mdInline(lines[i].replace(/^\d+\.\s+/, ""))}</li>`); i++; }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // paragraph (gather until blank / block start)
    const para = [];
    while (i < lines.length && lines[i].trim() && !/^(#{1,6}\s|>|[-*]\s|\d+\.\s|-{3,}\s*$)/.test(lines[i]) && !(lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") && lines[i + 1].includes("|"))) {
      para.push(lines[i]); i++;
    }
    if (para.length) out.push(`<p>${mdInline(para.join(" "))}</p>`);
    else { i++; }
  }
  return out.join("\n");
}


/* ---------- stats ---------- */
function buildStats() {
  const grid = document.getElementById("stat-grid");
  const stats = [
    { key: "rl", lbl: "强化学习论文与框架" },
    { key: "ascend", lbl: "昇腾与 NPU" },
    { key: "modeling", lbl: "模型架构" },
    { key: "agentic", lbl: "智能体研究" },
    { key: "ideas", lbl: "研究选题" },
  ];
  grid.innerHTML = stats
    .map((s) => `<a href="#${s.key}" class="stat"><div class="num">${dataStatus[s.key] === "ready" ? store[s.key].length : "..."}</div><div class="lbl">${s.lbl}${dataStatus[s.key] === "error" ? " · 加载失败" : ""}</div></a>`)
    .join("");
}

/* ---------- Data Quality Ledger (Overview) ---------- */
const PRIMARY_HOSTS = new Set([
  "arxiv.org", "github.com", "gitee.com", "huggingface.co", "hiascend.com", "docs.vllm.ai",
  "mindspore.cn", "pytorch.org", "docs.sglang.ai", "qwenlm.github.io", "ai.meta.com",
  "openai.com", "x.ai", "mimo.mi.com", "mimo.xiaomi.com", "seed.bytedance.com", "deepseek.com",
  "anthropic.com", "api-docs.deepseek.com", "blog.google",
]);
function hostOf(u) { const m = String(u || "").match(/^https?:\/\/([^/]+)/i); return m ? m[1].replace(/^www\./, "") : ""; }
function isPrimarySource(e) { const h = hostOf(e.url); return PRIMARY_HOSTS.has(h) || h.endsWith(".edu") || h.endsWith(".edu.cn"); }

function buildLedger() {
  const el = document.getElementById("data-ledger");
  if (!el) return;
  const KEYS = ["rl", "ascend", "modeling"];
  if (KEYS.some((key) => dataStatus[key] !== "ready")) {
    el.innerHTML = '<p class="dim">数据质量统计：等待研究数据加载完成。</p>';
    return;
  }
  const all = KEYS.flatMap((k) => (store[k] || []));
  const n = all.length || 1;
  const cnt = (f) => all.filter(f).length;
  const prim = cnt(isPrimarySource);
  const labelled = cnt((e) => e.confidence);
  const confirmedN = cnt((e) => ["confirmed", "确证"].includes(e.confidence));
  const secN = cnt((e) => ["secondary", "二手"].includes(e.confidence));
  const selfN = cnt((e) => ["self-reported", "自报"].includes(e.confidence));
  const models = all.filter((e) => ["model", "model-report"].includes(e.category));
  const md = models.length || 1;
  const mAsc = models.filter((e) => e.ascend).length;
  const aReady = models.filter((e) => e.ascend === "ready").length;
  const aPartial = models.filter((e) => e.ascend === "partial").length;
  const aNone = models.filter((e) => e.ascend === "none").length;
  const analysis = cnt((e) => e.analysis);

  const rows = [
    { lbl: "一手来源", c: prim, d: n, hint: `${n - prim} 来自媒体/二手`,
      tip: "信源来自一手/官方渠道(arXiv · HuggingFace · GitHub · 官方文档/厂商页)的占比。越高 = 越可溯源。" },
    { lbl: "可信度已标注", c: labelled, d: n, hint: `确证 ${confirmedN} · 二手 ${secN} · 自报 ${selfN}`,
      tip: "已标注信源可信度(确证 confirmed / 二手 secondary / 自报 self-reported)的条目占比。" },
    { lbl: "昇腾适配已标注", c: mAsc, d: md, hint: `就绪 ${aReady} · 部分 ${aPartial} · 无 ${aNone} · 共 ${models.length} 张模型卡`,
      tip: "在『模型卡』里已给出昇腾就绪度判断(就绪/部分/无)的占比。只对模型类条目计——算法/框架论文不适用。" },
    { lbl: "深入分析", c: analysis, d: n, hint: `附技术解读`,
      tip: "带 ▸ 深度分析段落(创新 / 性能 / 对昇腾意义)的条目占比,而非仅一句话摘要。" },
  ];
  const bar = (p) => `<span class="ledger-bar"><span style="width:${p}%"></span></span>`;
  el.innerHTML = `
    <div class="ledger-head">
      <h3>数据质量</h3>
      <span class="dim">${all.length} 条资料 · 强化学习、昇腾与模型架构</span>
    </div>
    <div class="ledger-grid">
      ${rows.map((r) => {
        const p = Math.round((r.c / r.d) * 100);
        return `<div class="ledger-cell" title="${escapeAttr(r.tip)}">
          <div class="ledger-top"><span>${escapeHtml(r.lbl)}</span><span class="ledger-pct">${p}%</span></div>
          ${bar(p)}
          <div class="ledger-hint dim">${r.c}/${r.d} · ${escapeHtml(r.hint)}</div>
        </div>`;
      }).join("")}
    </div>`;
}

/* ---------- Agentic RL trends block ---------- */
function renderAgenticTrends() {
  const el = document.getElementById("agentic-trends");
  if (!el) return;
  el.hidden = !agenticTrends.length;
  if (!agenticTrends.length) return;
  el.innerHTML = `<summary>趋势综述</summary>
    <div class="trend-grid">${agenticTrends.map((t, i) => `<div class="trend-card">
      <div class="trend-num">${String(i + 1).padStart(2, "0")}</div>
      <h4>${escapeHtml(t.title)}</h4>
      <p>${escapeHtml(t.body)}</p>
    </div>`).join("")}</div>`;
}

/* industry / academic track badge */
function trackBadge(track) {
  if (!track) return "";
  const map = { industry: ["工业界", "ind"], academic: ["学术", "acad"] };
  const m = map[track];
  if (!m) return "";
  return `<span class="track ${m[1]}" title="来源:${m[0]}">${m[0]}</span>`;
}

/* ---------- filters ---------- */
function uniqueTags(key) {
  const tags = new Set();
  (store[key] || []).forEach((e) => {
    if (e.category) tags.add(e.category);
    if (e.ascend) tags.add("ascend:" + e.ascend);
    if (e.analysis || (window.hasSavedAnalysis && window.hasSavedAnalysis(e))) tags.add("analyzed");
    (e.tags || []).forEach((t) => tags.add(t));
  });
  return [...tags].sort();
}

function buildFilterbars(){
  document.querySelectorAll('[data-filterbar]').forEach(bar=>{
    const key=bar.dataset.filterbar;
    const selected=activeFilters[key];
    const counts=new Map();
    for(const item of store[key]||[]){
      for(const tag of new Set([item.category,...(item.tags||[])])){
        if(tag) counts.set(tag,(counts.get(tag)||0)+1);
      }
    }
    const tags=uniqueTags(key).sort((a,b)=>(counts.get(b)||0)-(counts.get(a)||0));
    const pinned=new Set(tags.slice(0,7));
    const open=bar.dataset.open==='true';
    const chip=(tag,label,active)=>`<button type="button" class="chip${active?' active':''}" data-tag="${escapeAttr(tag)}" aria-pressed="${active}">${escapeHtml(label)}</button>`;
    bar.innerHTML=chip('__all','全部',!selected.size)+tags.map(tag=>chip(tag,tag,selected.has(tag))).join('')+
      (tags.length>pinned.size?'<button type="button" class="tag-expander"></button>':'');
    const extra=bar.querySelector('.tag-expander');
    function refresh(expanded){
      bar.dataset.open=String(expanded);
      let hidden=0;
      bar.querySelectorAll('[data-tag]').forEach(el=>{
        const tag=el.dataset.tag;
        const active=tag==='__all'?!selected.size:selected.has(tag);
        el.classList.toggle('active',active);
        el.setAttribute('aria-pressed',String(active));
        el.hidden=!expanded&&tag!=='__all'&&!active&&!pinned.has(tag);
        if(el.hidden) hidden++;
      });
      if(extra){
        extra.hidden=!expanded&&!hidden;
        extra.setAttribute('aria-expanded',String(expanded));
        extra.textContent=expanded?'收起标签 ↑':`更多标签 +${hidden}`;
      }
    }
    refresh(open);
    bar.onclick=e=>{
      if(e.target===extra){
        refresh(bar.dataset.open!=='true');
        if(bar.getBoundingClientRect().top<0) bar.scrollIntoView({block:'start'});
        return;
      }
      const tag=e.target.closest('[data-tag]')?.dataset.tag;
      if(!tag) return;
      if(tag==='__all') selected.clear();
      else if(selected.has(tag)) selected.delete(tag);
      else selected.add(tag);
      refresh(bar.dataset.open==='true');
      renderPanel(key);
      updateTabCounts();
    };
  });
}

/* ---------- rendering ---------- */
function matchesFilter(key, entry) {
  const f = activeFilters[key];
  if (f && f.size > 0) {
    const entryTags = new Set([entry.category, ...(entry.tags || [])]);
    if (entry.ascend) entryTags.add("ascend:" + entry.ascend);
    if (entry.analysis || (window.hasSavedAnalysis && window.hasSavedAnalysis(entry))) entryTags.add("analyzed");
    let ok = false;
    f.forEach((t) => { if (entryTags.has(t)) ok = true; });
    if (!ok) return false;
  }
  if (searchTerm) {
    const hay = JSON.stringify(entry).toLowerCase();
    if (!hay.includes(searchTerm) && !(key === "modeling" && modelMatches(entry.title, searchTerm))) return false;
  }
  return true;
}

function renderPanel(key) {
  const container = document.querySelector(`[data-cards="${key}"]`);
  if (!container) return;
  if (dataStatus[key] === "loading") {
    container.innerHTML = '<div class="empty" role="status">数据加载中...</div>';
    return;
  }
  if (dataStatus[key] === "error") {
    container.innerHTML = '<div class="empty">数据加载失败，内容未删除。<button class="ghost-btn" data-retry-domain>重试加载</button></div>';
    container.querySelector("[data-retry-domain]").addEventListener("click", () => loadDomainData(key));
    return;
  }
  if (key === "ideas") return renderIdeas();
  const items = (store[key] || []).filter((e) => matchesFilter(key, e));
  if (items.length === 0) {
    container.innerHTML = `<div class="empty">${store[key] && store[key].length ? "未找到匹配项，试试更换关键词或筛选条件。" : "尚未加载数据。"}</div>`;
    return;
  }
  const count = `<div class="result-count">显示 ${items.length} / ${store[key].length} 条${searchTerm ? ` · “${escapeHtml(searchTerm)}”` : ""}</div>`;
  if (key === "live") {
    container.innerHTML = count + items.map((e) => cardHTML(e, key)).join("");
    return;
  }
  container.innerHTML = count + [...groupByEntryDate(items)].map(([period, rows]) =>
    `<h3 class="card-period">${period || "日期未注明"}</h3>`
    + rows.map(({ entry }) => cardHTML(entry, key)).join("")
  ).join("");
}

/* derive a human source label from an explicit field or the URL host */
function inferSource(e) {
  if (e.source) return e.source;
  const u = e.url || "";
  const m = u.match(/^https?:\/\/([^/]+)/i);
  if (!m) return "";
  const host = m[1].replace(/^www\./, "");
  const MAP = {
    "arxiv.org": "arXiv", "huggingface.co": "Hugging Face", "github.com": "GitHub",
    "docs.vllm.ai": "vLLM docs", "seed.bytedance.com": "ByteDance Seed",
    "trendforce.com": "TrendForce", "tomshardware.com": "Tom's Hardware",
    "techpowerup.com": "TechPowerUp", "llm-stats.com": "llm-stats",
  };
  return MAP[host] || host;
}
/* "verified" must come from the entry itself. Falling back to the file's own
   "updated" date made every untouched card look freshly re-checked whenever any
   sibling entry changed — so when an entry carries no verification date, show
   none. */
function provenanceLine(e) {
  const src = inferSource(e);
  if (!src) return "";
  const verified = e.verified || "";
  return `<div class="provenance" title="${verified ? "数据来源与该条目的核验日期" : "数据来源(该条目尚无独立核验日期)"}">source: ${escapeHtml(src)}${verified ? ` · verified ${escapeHtml(verified)}` : ""}</div>`;
}

function cardHTML(e, key) {
  const meta = [e.org, e.year].filter(Boolean).join(" · ");
  const tags = (e.tags || []).map((t) => `<span class="t">${escapeHtml(t)}</span>`).join("");
  const slim = JSON.stringify({ title: e.title, org: e.org, year: e.year, category: e.category, innovation: e.innovation, summary: e.summary, url: e.url, tags: e.tags, analysis: e.analysis });
  const analyzed = !!e.analysis || (window.hasSavedAnalysis && window.hasSavedAnalysis(e));
  return `<article class="card">
    <div class="card-top">${e.category ? `<span class="cat">${escapeHtml(e.category)}</span>` : "<span></span>"}<span class="card-badges">${trackBadge(e.track)}${confBadge(e)}${ascendBadge(e)}</span></div>
    <h3>${hl(e.title || "Untitled")}</h3>
    ${meta ? `<div class="meta">${escapeHtml(meta)}</div>` : ""}
    ${provenanceLine(e)}
    ${e.innovation ? `<div class="innov">▸ ${hl(e.innovation)}</div>` : ""}
    ${e.summary ? `<p class="summary">${hl(e.summary)}</p>` : ""}
    <div class="tags">${tags}</div>
    <div class="card-actions">
      ${e.url ? `<a class="link" href="${escapeAttr(e.url)}" target="_blank" rel="noopener">查看来源 ↗</a>` : "<span></span>"}
      <span class="card-act-right">
        ${analyzed ? `<span class="saved-badge" title="Analysis available">已分析</span>` : ""}
        <button class="analyze-btn" data-entry="${escapeAttr(slim)}">${analyzed ? "查看分析" : "分析"}</button>
      </span>
    </div>
  </article>`;
}

// highlight the active search term inside escaped text
function hl(s) {
  const safe = escapeHtml(s);
  if (!searchTerm) return safe;
  try {
    const re = new RegExp("(" + searchTerm.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "ig");
    return safe.replace(re, "<mark>$1</mark>");
  } catch (_) { return safe; }
}

/* source-confidence badge: confirmed / secondary / self-reported */
function confBadge(e) {
  if (!e.confidence) return "";
  // keep in sync with OK_CONF in scripts/validate_data.py
  const map = {
    confirmed: ["确证", "conf"], secondary: ["二手", "sec"], "self-reported": ["自报", "self"],
    provisional: ["待核实", "prov"],
    "确证": ["确证", "conf"], "二手": ["二手", "sec"], "自报": ["自报", "self"],
    "待核实": ["待核实", "prov"],
  };
  const m = map[e.confidence];
  if (!m) return "";
  return `<span class="conf ${m[1]}" title="信源可信度: ${escapeAttr(e.confidence)}">${m[0]}</span>`;
}

/* Ascend-readiness badge (✅ ready / ⚠️ partial / ❌ none) */
function ascendBadge(e) {
  if (!e.ascend) return "";
  const map = {
    ready: { icon: "✅", label: "Ascend-ready" },
    partial: { icon: "⚠️", label: "Ascend partial" },
    none: { icon: "❌", label: "Not on Ascend" },
  };
  const m = map[e.ascend];
  if (!m) return "";
  const note = escapeAttr(e.ascendNote || m.label);
  return `<span class="ascend-badge ${escapeAttr(e.ascend)}" title="${note}">${m.icon} ${escapeHtml(m.label)}</span>`;
}

function renderIdeas() {
  const container = document.querySelector('[data-cards="ideas"]');
  if (!container) return;
  const items = (store.ideas || []).filter((e) => matchesFilter("ideas", e));
  if (items.length === 0) {
    container.innerHTML = `<div class="empty">No ideas match.</div>`;
    return;
  }
  container.innerHTML = items.map(ideaHTML).join("");
}

function ideaHTML(e) {
  const bar = (cls, v) => `<div class="rating">${cls[0].toUpperCase() + cls.slice(1)}: ${v}/5
    <div class="bar ${cls}"><span style="width:${(v / 5) * 100}%"></span></div></div>`;
  const steps = (e.steps || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("");
  return `<article class="idea">
    <h3>${escapeHtml(e.title)}</h3>
    <p class="pitch">${escapeHtml(e.pitch || "")}</p>
    <div class="ratings">
      ${bar("impact", e.impact ?? 0)}
      ${bar("difficulty", e.difficulty ?? 0)}
      ${bar("novelty", e.novelty ?? 0)}
    </div>
    ${e.why ? `<div class="why"><strong>Why now:</strong> ${escapeHtml(e.why)}</div>` : ""}
    ${e.minimumExperiment ? `<div class="why"><strong>Minimum experiment:</strong> ${escapeHtml(e.minimumExperiment)}</div>` : ""}
    ${e.successMetric ? `<div class="why"><strong>Success metric:</strong> ${escapeHtml(e.successMetric)}</div>` : ""}
    ${steps ? `<div class="why"><strong>First steps:</strong><ul>${steps}</ul></div>` : ""}
    ${(e.tags || []).length ? `<div class="tags">${(e.tags || []).map((t) => `<span class="t">${escapeHtml(t)}</span>`).join("")}</div>` : ""}
  </article>`;
}

/* ---------- tabs / search ---------- */
function activateTab(name, push) {
  const tab = [...document.querySelectorAll(".tab")].find(t=>t.dataset.tab===name);
  const panel = document.getElementById(name);
  if (!tab || !panel) return;
  document.querySelectorAll(".tab").forEach((t) => {
    const on = t === tab;
    t.classList.toggle("active", on);
    t.setAttribute("aria-selected", on ? "true" : "false");
    t.tabIndex = on ? 0 : -1;
    if (on) { try { t.scrollIntoView({ inline: "nearest", block: "nearest" }); } catch (e) {} }
  });
  document.querySelectorAll(".panel").forEach((p) => {
    const on = p === panel;
    p.classList.toggle("active", on);
    if (on) p.removeAttribute("hidden"); else p.setAttribute("hidden", "");
  });
  if (push && location.hash.slice(1) !== name) {
    if(name==="blog") location.hash=name;
    else history.replaceState(null, "", "#" + name);
    window.scrollTo({top:0,behavior:"instant"});
  }
}

function wireTabs() {
  const tabs = [...document.querySelectorAll(".tab:not([hidden])")];
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.tab, true));
  });
  // standard tablist keyboard interaction: ←/→/Home/End move focus + activate
  const tablist = document.getElementById("tabs");
  if (tablist) {
    tablist.addEventListener("keydown", (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
      const cur = tabs.indexOf(document.activeElement);
      if (cur < 0) return;
      e.preventDefault();
      let next = cur;
      if (e.key === "ArrowRight") next = (cur + 1) % tabs.length;
      else if (e.key === "ArrowLeft") next = (cur - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabs.length - 1;
      tabs[next].focus();
      activateTab(tabs[next].dataset.tab, true);
    });
  }
  // deep-link: open the tab named in the URL hash, and react to back/forward
  const fromHash = () => {
    if (location.hash === "#blog/dispatch-48-november-brief") history.replaceState(null, "", "#timeline");
    const name = location.hash.slice(1).split("/")[0];
    if (name && document.getElementById(name)) activateTab(name, false);
    else if (!name) activateTab("overview", false);
  };
  window.addEventListener("hashchange", fromHash);
  fromHash();
  // number keys 1..9 jump to tabs (when not typing in a field)
  document.addEventListener("keydown", (e) => {
    if (!/^[1-9]$/.test(e.key) || document.querySelector("dialog[open]")) return;
    const el = document.activeElement;
    if (el && /INPUT|TEXTAREA|SELECT/.test(el.tagName)) return;
    if (tabs[+e.key - 1]) tabs[+e.key - 1].click();
  });
}

/* mobile: fade hints on the .tabs strip when it can scroll left/right (CSS draws the fades) */
function wireTabsScrollHint() {
  const tabs = document.querySelector(".tabs");
  if (!tabs) return;
  const upd = () => {
    const canL = tabs.scrollLeft > 4;
    const canR = tabs.scrollLeft + tabs.clientWidth < tabs.scrollWidth - 4;
    tabs.classList.toggle("fade-l", canL);
    tabs.classList.toggle("fade-r", canR);
  };
  let ticking = false;
  tabs.addEventListener("scroll", () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => { ticking = false; upd(); });
  }, { passive: true });
  window.addEventListener("resize", upd);
  upd();
  // bring the active tab into view on load (only when the strip actually overflows)
  if (tabs.scrollWidth > tabs.clientWidth) {
    const active = tabs.querySelector(".tab.active");
    if (active) { try { active.scrollIntoView({ inline: "center", block: "nearest" }); } catch (e) {} }
  }
}

function updateTabCounts() {
  ["rl", "ascend", "modeling", "agentic", "ideas", "live"].forEach((key) => {
    const tab = document.querySelector(`.tab[data-tab="${key === "live" ? "live" : key}"]`);
    if (!tab) return;
    let sup = tab.querySelector(".tab-count");
    if (!searchTerm) { if (sup) sup.remove(); return; }
    const n = (store[key] || []).filter((e) => matchesFilter(key, e)).length;
    if (!sup) { sup = document.createElement("sup"); sup.className = "tab-count"; tab.appendChild(sup); }
    sup.textContent = n;
    sup.classList.toggle("zero", n === 0);
  });
  // blog tab badge — counts matching Dispatch posts
  const blogTab = document.querySelector('.tab[data-tab="blog"]');
  if (blogTab) {
    let sup = blogTab.querySelector(".tab-count");
    if (!searchTerm) { if (sup) sup.remove(); return; }
    const n = window.__blogMatches
      ? (window.__blogPosts || []).filter(window.__blogMatches).length
      : (window.__blogPosts || []).filter((p) =>
          (p.title + " " + (p.subtitle || "") + " " + (p.tags || []).join(" ")).toLowerCase().includes(searchTerm)).length;
    if (!sup) { sup = document.createElement("sup"); sup.className = "tab-count"; blogTab.appendChild(sup); }
    sup.textContent = n;
    sup.classList.toggle("zero", n === 0);
  }
}

function wireSearch() {
  const box = document.getElementById("search");
  box.addEventListener("input", () => {
    searchTerm = box.value.trim().toLowerCase();
    ["rl", "ascend", "modeling", "agentic", "ideas", "live"].forEach(renderPanel);
    window.__refreshBlogIndex && window.__refreshBlogIndex();
    updateTabCounts();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.closest("input,textarea,[contenteditable],dialog,.analyst-panel")) { e.preventDefault(); box.focus(); }
    if (e.key === "Escape" && document.activeElement === box && box.value) {
      box.value = "";
      box.dispatchEvent(new Event("input"));
    }
  });
}

/* ---------- live papers (best-effort client-side) ---------- */

/* The feed distinguishes "checked" (last refresh attempt) from "updated" (last
   attempt that actually returned papers). When a refresh fails the script keeps
   the previous items and sets stale=true — say so rather than showing a fresh
   timestamp over unchanged content. */
function renderFeedStatus(status, payload) {
  if (!status) return;
  const meta = payload || storeMeta.live || {};
  const n = (store.live || []).length;
  if (!n) {
    status.textContent = "No cached feed. Run scripts/fetch_arxiv.py or the GitHub Action.";
    return;
  }
  const pinned = Number(meta.pinned) || 0;
  const live = meta.live != null ? Number(meta.live) : Math.max(0, n - pinned);
  const parts = [`${n} entries`];
  if (pinned || live) parts.push(`${pinned} 置顶 + ${live} 自动`);
  if (meta.updated) parts.push(`内容更新于 ${String(meta.updated).slice(0, 10)}`);
  if (meta.stale) {
    const checked = meta.checked ? String(meta.checked).slice(0, 10) : "";
    const failed = (meta.buckets_failed || []).length;
    status.innerHTML = `${escapeHtml(parts.join(" · "))}
      <span class="feed-stale" title="上次刷新未取回新论文,显示的是最后一次成功的数据">
        ⚠ 上次刷新失败${checked ? `(${escapeHtml(checked)} 尝试)` : ""}${failed ? ` · ${failed} 个查询全部失败` : ""} — 内容未变
      </span>`;
  } else {
    status.textContent = parts.join(" · ");
  }
}

function wireLive() {
  const btn = document.getElementById("live-refresh");
  const reloadBtn = document.getElementById("live-reload");
  const status = document.getElementById("live-status");
  renderFeedStatus(status);
  if (reloadBtn) {
    reloadBtn.addEventListener("click", async () => {
      status.textContent = "Reloading data/feed.json…";
      const payload = await loadJSON(DATA_SOURCES.live + "?t=" + Date.now());
      const items = payload && (payload.items || (Array.isArray(payload) ? payload : null));
      if (items) {
        store.live = items;
        storeMeta.live = payload;
        dataStatus.live = "ready";
        renderPanel("live");
        buildFilterbars();
        renderFeedStatus(status, payload);
        renderDataStatus();
      } else {
        status.textContent = "Couldn't load data/feed.json.";
      }
    });
  }
  btn.addEventListener("click", async () => {
    status.textContent = "Trying arXiv (may be blocked by CORS in-browser)…";
    const fresh = await tryArxivLive();
    if (fresh && fresh.length) {
      store.live = fresh;
      dataStatus.live = "ready";
      renderPanel("live");
      buildFilterbars();
      renderDataStatus();
      status.textContent = `Fetched ${fresh.length} live entries.`;
    } else {
      status.textContent = "Live in-browser fetch blocked (CORS). Use scripts/fetch_arxiv.py to refresh data/feed.json instead.";
    }
  });
}

async function tryArxivLive() {
  // arXiv API has no CORS headers; this will usually fail in-browser — that's expected.
  const q = encodeURIComponent('(abs:"reinforcement learning" AND abs:LLM) OR abs:"Ascend NPU"');
  const url = `https://export.arxiv.org/api/query?search_query=${q}&sortBy=submittedDate&sortOrder=descending&max_results=20`;
  try {
    const res = await fetch(url);
    const xml = await res.text();
    const doc = new DOMParser().parseFromString(xml, "text/xml");
    return [...doc.querySelectorAll("entry")].map((en) => ({
      title: text(en, "title"),
      org: (en.querySelector("author name") || {}).textContent || "",
      year: (text(en, "published") || "").slice(0, 10),
      summary: (text(en, "summary") || "").trim().slice(0, 280) + "…",
      url: (en.querySelector("id") || {}).textContent || "",
      category: "arxiv-live",
      tags: ["live"],
    }));
  } catch (e) {
    return null;
  }
}
const text = (el, sel) => { const n = el.querySelector(sel); return n ? n.textContent : ""; };

/* ---------- model comparison: evidence groups never share a ranking ---------- */
async function wireCompare() {
  const wrap = document.getElementById("compare-wrap");
  if (!wrap) return;
  const d = await loadJSON("data/compare.json");
  if (!d || d.schemaVersion !== 2) {
    wrap.innerHTML = '<p>模型对比数据暂不可用。<button class="ghost-btn" id="compare-retry">重试加载</button></p>';
    wrap.querySelector("#compare-retry").addEventListener("click", () => wireCompare());
    return;
  }
  wrap.innerHTML = `
    <div class="cmp-head"><h3>模型对比</h3><span class="cmp-date">核验于 ${escapeHtml(d.updated)}</span></div>
    <p class="cmp-context">${escapeHtml(d.note)}</p>
    <fieldset class="cmp-evidence"><legend class="sr-only">成绩来源</legend>
      <label><input type="radio" name="cmp-evidence" value="independent" checked> 独立评测</label>
      <label><input type="radio" name="cmp-evidence" value="vendor"> 厂商报告</label>
    </fieldset>
    <div class="cmp-metricbar"><label for="cmp-metric">评测集</label><select id="cmp-metric"></select>
      <a class="link" id="cmp-shortcut"></a></div>
    <p id="cmp-status" class="sr-only" role="status"></p>
    <div id="metric-chart"></div>
    <details class="cmp-details"><summary>待补充同口径成绩 · ${d.pending.length} 个模型</summary>
      <ul class="cmp-pending">${d.pending.map((p) => `<li><strong>${escapeHtml(p.model)}</strong>
        <span>${escapeHtml(p.reason)}</span> ${comparisonLink(p.sourceUrl, "模型来源")}</li>`).join("")}</ul>
    </details>
    <details class="cmp-details" id="cmp-history"><summary>历史快照 · ${escapeHtml(d.archive.date)}</summary>
      <p class="cmp-caution">${escapeHtml(d.archive.note)}</p>
      <div id="cmp-history-content"></div>
    </details>`;

  const select = wrap.querySelector("#cmp-metric");
  const shortcut = wrap.querySelector("#cmp-shortcut");
  const main = d.metrics.find((m) => m.id === d.default);
  const detail = d.metrics.find((m) => m.id === "gpt-6-3-astra");
  const route = "#overview/models";
  const metricLink = (id) => id === d.default ? route : route + "/" + id;
  const draw = () => {
    const metric = d.metrics.find((m) => m.id === select.value);
    shortcut.hidden = metric === main && !detail;
    shortcut.textContent = metric === main ? "查看 GPT-6.3 六档推理" : "返回综合对比";
    shortcut.href = metricLink(metric === main && detail ? detail.id : d.default);
    const items = comparisonItems(metric, searchTerm);
    wrap.querySelector("#metric-chart").innerHTML = renderComparisonMetric(metric, items);
    wrap.querySelector("#cmp-status").textContent = `${metric.label}，${items.length} 条记录，${metric.comparable ? "同组分数降序" : "报告原顺序，不排名"}。`;
  };
  const setMetric = (metric) => {
    const metrics = d.metrics.filter((m) => m.evidence === metric.evidence);
    wrap.querySelector(`input[name="cmp-evidence"][value="${metric.evidence}"]`).checked = true;
    select.innerHTML = metrics.map((m) => `<option value="${escapeAttr(m.id)}">${escapeHtml(m.label)}</option>`).join("");
    select.value = metric.id;
    draw();
  };
  const followLink = () => {
    if (location.hash !== route && !location.hash.startsWith(route + "/")) return;
    const id = location.hash.split("/")[2];
    setMetric(d.metrics.find((m) => m.id === id) || main);
    requestAnimationFrame(() => {
      if (!wrap.getClientRects().length) return;
      wrap.style.scrollMarginTop = document.querySelector(".research-top").offsetHeight + "px";
      wrap.scrollIntoView({ block: "start", behavior: "instant" });
    });
  };
  wrap.querySelector(".cmp-evidence").addEventListener("change", (event) => {
    const evidence = event.target.value;
    setMetric(evidence === main.evidence ? main : d.metrics.find((m) => m.evidence === evidence));
    history.replaceState(null, "", metricLink(select.value));
  });
  select.addEventListener("change", () => {
    draw();
    history.replaceState(null, "", metricLink(select.value));
  });
  document.getElementById("search").addEventListener("input", draw);
  window.addEventListener("hashchange", followLink);
  document.querySelector('a[href="#overview/models"]').addEventListener("click", () => {
    if (location.hash === route) followLink();
  });
  followLink();
  if (!select.value) setMetric(main);

  let archiveLoading = false;
  let archiveLoaded = false;
  wrap.querySelector("#cmp-history").addEventListener("toggle", async (event) => {
    if (!event.target.open || archiveLoaded || archiveLoading) return;
    archiveLoading = true;
    const content = wrap.querySelector("#cmp-history-content");
    content.textContent = "历史记录加载中…";
    const archive = await loadJSON(d.archive.url);
    archiveLoading = false;
    if (!archive) {
      content.textContent = "历史记录暂不可用。重新展开可重试。";
      return;
    }
    archiveLoaded = true;
    content.innerHTML = `
      <div class="cmp-metricbar"><label for="cmp-history-metric">旧评测集</label>
        <select id="cmp-history-metric">${archive.metrics.list.map((m) => `<option value="${escapeAttr(m.id)}">${escapeHtml(m.label)}</option>`).join("")}</select></div>
      <div id="cmp-history-scores"></div>
      <details class="cmp-details"><summary>旧模型规格、注意力与硬件记录</summary>
        ${comparisonLegacyTable(archive.models)}
        <h4 class="cmp-sub">历史注意力设计</h4>${comparisonLegacyTable(archive.attention)}
        ${archive.accelerators ? `<h4 class="cmp-sub">${escapeHtml(archive.accelerators.title)}</h4>${comparisonLegacyTable(archive.accelerators)}
        <p class="cmp-context">${escapeHtml(archive.accelerators.note || "")}</p>` : ""}
        <p class="cmp-context">${escapeHtml(archive.note)}</p>
        <a href="${escapeAttr(d.archive.doc)}" class="link">历史深读文档</a>
      </details>`;
    const historySelect = content.querySelector("#cmp-history-metric");
    const drawHistory = () => {
      const metric = archive.metrics.list.find((m) => m.id === historySelect.value);
      content.querySelector("#cmp-history-scores").innerHTML = renderHistoricalMetric(metric);
    };
    historySelect.addEventListener("change", drawHistory);
    drawHistory();
  });
}

function comparisonLink(url, label) {
  if (!/^https:\/\//.test(url || "")) return "来源未记录";
  return `<a class="link" href="${escapeAttr(url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)}</a>`;
}

function fmtScore(m, v) {
  if (!Number.isFinite(v)) return "未收录";
  if (m.unit === "tok") return v >= 1e6 ? (v / 1e6) + "M" : (v / 1e3) + "K";
  if (m.unit === "$") return "$" + v;
  if (m.unit === "%") return v + "%";
  return "" + v;
}

function modelMatches(name, query) {
  const normalize = (s) => s.toLowerCase().replace(/[\s._‑–-]/g, "");
  const term = normalize(query);
  return term.length > 0 && normalize(name).includes(term);
}

function comparisonItems(m, query = "") {
  const items = query ? m.items.filter((i) => modelMatches(i.model + " " + i.setting, query)) : m.items.slice();
  // Different harnesses and vendor reports retain source order, never a shared rank.
  if (m.evidence !== "independent" || !m.comparable) return items;
  return items.sort((a, b) => {
    if (!Number.isFinite(a.score)) return Number.isFinite(b.score) ? 1 : 0;
    if (!Number.isFinite(b.score)) return -1;
    return b.score - a.score;
  });
}

function renderComparisonMetric(m, items) {
  if (!m) return "";
  if (!items) items = comparisonItems(m);
  const ranked = m.evidence === "independent" && m.comparable;
  const max = m.unit === "%" ? 100 : Math.max(1, ...m.items.map((i) => Number.isFinite(i.score) ? i.score : 0));
  const tasks = "taskMinutes" in m.items[0];
  const output = "taskOutputTokens" in m.items[0];
  const scoreTitle = m.unit === "index" ? "成绩（指数）" : "成绩（%）";
  const columns = tasks
    ? ["模型 / 档位", scoreTitle, output ? "每任务输出 / 耗时" : "每任务费用 / 耗时", "证据"]
    : ["模型 / 版本", m.harness === "mixed" ? "推理档位 / 工具" : "推理档位", scoreTitle, "证据"];
  const rows = items.map((i) => {
    const bar = ranked && Number.isFinite(i.score) ? `<span class="cmp-score-track" aria-hidden="true"><span style="width:${Math.max(0, Math.min(100, i.score / max * 100)).toFixed(1)}%"></span></span>` : "";
    const amount = output ? i.taskOutputTokens : i.taskCostUsd;
    const value = !Number.isFinite(amount) ? "—" : output ? amount.toLocaleString("en-US") + " tokens" : "$" + amount.toFixed(2);
    const duration = Number.isFinite(i.taskMinutes) ? i.taskMinutes.toFixed(1) + " 分钟" : "—";
    const setting = escapeHtml(i.setting) + (i.harness ? `<small>${escapeHtml(i.harness)}</small>` : "");
    return `<tr><th scope="row">${escapeHtml(i.model)}${tasks ? `<small>${setting}</small>` : ""}</th>
      ${tasks ? "" : `<td>${setting}</td>`}
      <td class="cmp-score"><span>${escapeHtml(fmtScore(m, i.score))}</span>${bar}${i.missingReason ? `<small>${escapeHtml(i.missingReason)}</small>` : ""}</td>
      ${tasks ? `<td>${value}<small>${duration}</small></td>` : ""}
      <td>${comparisonLink(i.sourceUrl, tasks ? "原文" : "原始记录")}</td></tr>`;
  }).join("");
  return `
    <div class="cmp-result-head"><h4>${escapeHtml(m.benchmark)} <span>v${escapeHtml(m.version)}</span></h4>
      <span class="cmp-provenance ${m.evidence === "vendor" ? "vendor" : ""}">${m.evidence === "vendor" ? "厂商报告 · 非独立复测" : "独立评测"}</span></div>
    <details class="cmp-method"><summary>评测方法与数据来源 · ${escapeHtml(m.capturedAt)}</summary>
    <dl class="cmp-meta">
      <div><dt>评测 / 报告方</dt><dd>${escapeHtml(m.evaluator)}</dd></div>
      <div><dt>工具配置</dt><dd>${escapeHtml(m.harness === "mixed" ? "不统一，逐行注明" : m.harness)}</dd></div>
      <div><dt>来源发布日期</dt><dd>${escapeHtml(m.publishedAt || "持续更新，未列单次发布日期")}</dd></div>
      <div><dt>采集 / 实测日期</dt><dd>${escapeHtml(m.capturedAt)} / ${escapeHtml(m.evaluationDate || "来源未披露逐模型实测日期")}</dd></div>
    </dl>
    <p class="cmp-context">${escapeHtml(m.protocol)} ${escapeHtml(m.budget)}</p>
    <p class="cmp-sources">${comparisonLink(m.sourceUrl, "成绩来源")} · ${comparisonLink(m.methodologyUrl, "评测方法")}</p></details>
    <p class="cmp-caution">${escapeHtml(m.note)}</p>
    <div class="cmp-scroll" tabindex="0" role="region" aria-label="${escapeAttr(m.label)}成绩表">
      <table class="cmp cmp-current${tasks ? " cmp-tasks" : ""}"><caption>${tasks ? "推理预算各异 · 每任务均值 · — 表示缺少数据" : ranked ? "同组成绩 · 不等于同预算排名" : "报告原顺序 · 不作统一排名"}</caption>
        <thead><tr>${columns.map((label) => tasks && label === scoreTitle ? `<th scope="col" aria-label="${scoreTitle}">指数</th>` : `<th scope="col">${label}</th>`).join("")}</tr></thead>
        <tbody>${rows || '<tr><td colspan="4">本组没有匹配的记录，请调整顶部搜索词或切换评测集。</td></tr>'}</tbody></table></div>`;
}

function renderHistoricalMetric(m) {
  return `<p class="cmp-context">旧记录原顺序，未经统一口径复核。${escapeHtml(m.note || "")}</p>
    <div class="cmp-scroll" tabindex="0" role="region" aria-label="历史成绩表"><table class="cmp cmp-current">
      <caption>历史记录 · 不参与当前排名</caption>
      <thead><tr><th scope="col">旧模型 / 配置标签</th><th scope="col">旧值 (${escapeHtml(m.unit)})</th><th scope="col">证据状态</th></tr></thead>
      <tbody>${m.items.map((i) => `<tr><th scope="row">${escapeHtml(i.model)}</th><td>${escapeHtml(fmtScore(m, i.score))}</td><td>逐项来源与设置未复核</td></tr>`).join("")}</tbody>
    </table></div>`;
}

function comparisonLegacyTable(t) {
  return `<div class="cmp-scroll" tabindex="0" role="region" aria-label="历史规格表"><table class="cmp"><thead><tr>
    ${t.columns.map((c) => `<th scope="col">${escapeHtml(c)}</th>`).join("")}</tr></thead>
    <tbody>${t.rows.map((r) => `<tr>${r.map((c, i) => i ? `<td>${escapeHtml(c)}</td>` : `<th scope="row">${escapeHtml(c)}</th>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

/* ---------- training curves (SVG, no deps) ---------- */
let curvesData = null;
const METRIC_LABELS = {
  reward_mean: "Reward (mean)", kl: "KL", entropy: "Entropy",
  response_length: "Response length",
};
const DEVICE_COLORS = { gpu: "#5ad1a0", npu: "#f0a85a" };
const FALLBACK_COLORS = ["#6aa6ff", "#c98bff", "#ff8a8a", "#e2c84b"];
const metricLabel = (m) => METRIC_LABELS[m] || m;
const curveColor = (device, i) => DEVICE_COLORS[device] || FALLBACK_COLORS[i % FALLBACK_COLORS.length];

async function wireCurves() {
  const status = document.getElementById("curve-status");
  const sel = document.getElementById("curve-metric");
  if (!sel) return;
  const payload = await loadJSON("data/curves.json");
  if (!payload || !payload.experiments || !payload.experiments.length) {
    if (status) status.textContent = "No data/curves.json yet — run tools/logs_to_dashboard.py --synthetic.";
    return;
  }
  curvesData = payload;
  // The tab ships hidden so a synthetic demo never looks like a result. It
  // reveals itself the moment curves.json carries a measured run, so publishing
  // a real experiment is the only step needed to surface the page.
  const hasMeasured = (payload.experiments || []).some((e) => e.meta && e.meta.synthetic === false);
  if (hasMeasured) {
    const tabBtn = document.getElementById("tab-training");
    if (tabBtn) tabBtn.hidden = false;
  }
  renderCurveMeta(payload);
  renderPublishedCurves(payload);
  const metrics = [];
  payload.experiments.forEach((e) =>
    Object.keys(e.metrics || {}).forEach((m) => { if (!metrics.includes(m)) metrics.push(m); }));
  sel.innerHTML = metrics.map((m) => `<option value="${escapeAttr(m)}">${escapeHtml(metricLabel(m))}</option>`).join("");
  sel.addEventListener("change", () => renderCurve(sel.value));
  if (status) {
    const upd = payload.updated ? ` · updated ${String(payload.updated).slice(0, 10)}` : "";
    const published = (payload.publishedEvidence || []).length;
    const real = published ? ` · ${published} published real run(s)` : "";
    status.textContent = `${payload.experiments.length} interactive run(s)${real}${upd}`;
  }
  if (metrics.length) renderCurve(metrics[0]);
}

/* Experiment metadata panel — makes provenance of the curves explicit */
function renderCurveMeta(payload) {
  const el = document.getElementById("curve-meta");
  if (!el) return;
  const exps = payload.experiments || [];
  const isSynthetic = payload.synthetic || exps.some((e) => e.meta && e.meta.synthetic);
  const COLS = [
    ["model", "Model"], ["dataset", "Dataset"], ["hardware", "Hardware"],
    ["framework", "Framework"], ["precision", "Precision"], ["seed", "Seed"],
  ];
  const banner = isSynthetic
    ? `<div class="curve-synth">⚠ Synthetic demo data — illustrative shapes, not measured results. Replace via <code>ascend-rl-bench/tools/logs_to_dashboard.py --log train.log --env env.json</code>.</div>`
    : `<div class="curve-synth real">✓ Parsed from real training logs.</div>`;
  const head = `<tr><th>Run</th>${COLS.map(([, l]) => `<th>${escapeHtml(l)}</th>`).join("")}</tr>`;
  const rows = exps.map((e) => {
    const m = e.meta || {};
    const cells = COLS.map(([k]) => `<td>${m[k] !== undefined && m[k] !== "" ? escapeHtml(String(m[k])) : "—"}</td>`).join("");
    return `<tr><td class="rowhead">${escapeHtml(e.name)} · ${escapeHtml(e.device || "")}</td>${cells}</tr>`;
  }).join("");
  el.innerHTML = `${banner}<div class="cmp-scroll"><table class="cmp">${head}${rows}</table></div>${runSourceHTML(exps)}`;
}

/* Per-run traceability: which log produced the curve, its hash, and the stack it
   ran on. A measured curve without this is just a shape. */
function runSourceHTML(exps) {
  const withSource = exps.filter((e) => e.source && e.source.logSha256);
  if (!withSource.length) return "";
  const items = withSource.map((e) => {
    const s = e.source;
    const env = s.env || {};
    const stack = Object.entries(env.stack || {}).map(([k, v]) => `${k} ${v}`).join(", ");
    const bits = [];
    if (s.steps) bits.push(`${s.steps} steps${s.stepRange ? ` (${s.stepRange[0]}–${s.stepRange[1]})` : ""}`);
    bits.push(`log sha256 <code>${escapeHtml(String(s.logSha256).slice(0, 12))}…</code>`);
    if (stack) bits.push(escapeHtml(stack));
    if (env.git && env.git.commit) {
      bits.push(`commit <code>${escapeHtml(env.git.commit.slice(0, 7))}</code>${env.git.dirty ? " <em>(dirty tree)</em>" : ""}`);
    }
    return `<li><strong>${escapeHtml(e.name)} · ${escapeHtml(e.device || "")}</strong> — ${bits.join(" · ")}</li>`;
  }).join("");
  return `<div class="curve-source"><div class="curve-source-title">Run provenance</div><ul>${items}</ul></div>`;
}

function renderPublishedCurves(payload) {
  const el = document.getElementById("curve-evidence");
  if (!el) return;
  const runs = payload.publishedEvidence || [];
  if (!runs.length) {
    el.innerHTML = "";
    return;
  }
  const runHtml = runs.map((run) => {
    const charts = (run.charts || []).map((chart) => `<figure>
      <a href="${escapeAttr(chart.originalUrl || chart.asset)}" target="_blank" rel="noopener">
        <img src="${escapeAttr(chart.asset)}" alt="${escapeAttr(chart.metric)} from ${escapeAttr(run.hardware)}" loading="lazy">
      </a>
      <figcaption>${escapeHtml(chart.metric)}</figcaption>
    </figure>`).join("");
    const facts = [
      ["Model", run.model], ["Algorithm", run.algorithm], ["Workload", run.dataset],
      ["Hardware", run.hardware], ["Stack", run.stack], ["Reported", run.reported],
    ].map(([label, value]) => `<div><dt>${escapeHtml(label)}</dt><dd>${escapeHtml(value || "-")}</dd></div>`).join("");
    return `<article class="curve-evidence-run">
      <div class="curve-evidence-title">
        <div><span class="evidence-badge">REAL 910B TELEMETRY</span><h4>${escapeHtml(run.name)}</h4></div>
        <a href="${escapeAttr(run.sourceUrl)}" target="_blank" rel="noopener">Open primary source &#8599;</a>
      </div>
      <dl class="curve-evidence-facts">${facts}</dl>
      <div class="curve-evidence-grid">${charts}</div>
      <p class="curve-evidence-caveat"><strong>Scope:</strong> ${escapeHtml(run.caveat || "")}</p>
      <p class="provenance">${escapeHtml(run.sourceType || "published run")} · verified ${escapeHtml(run.verified || "-")} · point-level samples ${run.rawSamples ? "available" : "not published"}</p>
    </article>`;
  }).join("");
  el.innerHTML = `<div class="curve-evidence-head"><h3>Published 910B evidence</h3><span>Source-preserving snapshots; not digitized into synthetic points.</span></div>${runHtml}`;
}

function renderCurve(metric) {
  const chart = document.getElementById("curve-chart");
  const legend = document.getElementById("curve-legend");
  if (!chart || !curvesData) return;
  const series = [];
  curvesData.experiments.forEach((e, i) => {
    const pts = (e.metrics || {})[metric];
    if (pts && pts.length) series.push({ label: `${e.name} · ${e.device}`, color: curveColor(e.device, i), points: pts });
  });
  if (!series.length) {
    chart.innerHTML = `<div class="empty">No data for ${escapeHtml(metric)}.</div>`;
    legend.innerHTML = "";
    return;
  }
  chart.innerHTML = svgLineChart(series, metricLabel(metric));
  legend.innerHTML = series.map((s) =>
    `<span class="lg"><span class="sw" style="background:${s.color}"></span>${escapeHtml(s.label)}</span>`).join("");
}

function svgLineChart(series, title) {
  const W = 860, H = 340, padL = 52, padR = 16, padT = 18, padB = 36;
  const xs = [], ys = [];
  series.forEach((s) => s.points.forEach((p) => { xs.push(p[0]); ys.push(p[1]); }));
  let xmin = Math.min(...xs), xmax = Math.max(...xs);
  let ymin = Math.min(...ys), ymax = Math.max(...ys);
  if (xmin === xmax) xmax = xmin + 1;
  if (ymin === ymax) { ymin -= 1; ymax += 1; }
  const pad = (ymax - ymin) * 0.08; ymin -= pad; ymax += pad;
  const X = (x) => padL + ((x - xmin) / (xmax - xmin)) * (W - padL - padR);
  const Y = (y) => H - padB - ((y - ymin) / (ymax - ymin)) * (H - padT - padB);
  const fmt = (v) => (Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01)) ? v.toPrecision(3) : (Math.round(v * 1000) / 1000);

  let g = "";
  for (let i = 0; i <= 4; i++) {
    const yv = ymin + (i / 4) * (ymax - ymin), y = Y(yv);
    g += `<line class="grid" x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}"/>`;
    g += `<text class="tick" x="${padL - 6}" y="${y + 3}" text-anchor="end">${fmt(yv)}</text>`;
  }
  [xmin, (xmin + xmax) / 2, xmax].forEach((xv) => {
    g += `<text class="tick" x="${X(xv)}" y="${H - padB + 16}" text-anchor="middle">${Math.round(xv)}</text>`;
  });
  const axes = `<line class="axis" x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}"/>` +
    `<line class="axis" x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}"/>`;
  const lines = series.map((s) => {
    const d = s.points.map((p) => `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(" ");
    return `<polyline class="ser" points="${d}" stroke="${s.color}"/>`;
  }).join("");
  const labels = `<text class="tick" x="${padL}" y="${padT - 4}">${escapeHtml(title)}</text>` +
    `<text class="tick" x="${W - padR}" y="${H - 4}" text-anchor="end">step →</text>`;
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="${escapeAttr(title)} curve">${g}${axes}${lines}${labels}</svg>`;
}

/* ---------- utils ---------- */
function setLastUpdated() {
  const latest = Object.values(storeUpdated).filter(Boolean).sort().at(-1);
  document.getElementById("last-updated").textContent =
    latest ? "最近更新 · " + latest : "mission717 · 研究库";
}
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function escapeAttr(s) { return escapeHtml(s); }

// re-render all card panels (used by analyst.js after saving an analysis)
window.refreshDashboard = () => ["rl", "ascend", "modeling", "live"].forEach(renderPanel);

init().catch((error) => window.__dashboardLoadError(error));
