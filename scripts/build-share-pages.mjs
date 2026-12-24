#!/usr/bin/env node
/**
 * build-share-pages.mjs — per-post share assets for the SPA blog.
 *
 * Generates, for every post in data/blog.json:
 *   1. assets/og/<id>.png   — 1200×630 share card (unique title per post)
 *   2. p/<id>.html          — static snapshot page with per-post <title>/description/og:*
 *                             meta (crawlers & link unfurlers read these), a static
 *                             excerpt for indexing, and an instant redirect into the SPA
 * Plus sitemap.xml listing the homepage + all snapshot pages.
 *
 * Re-runnable: run again after adding posts (only missing/changed og images are re-rendered
 * unless --force). Requires local playwright-core + the preinstalled Chromium.
 *
 *   node scripts/build-share-pages.mjs [--force]
 */
import fs from "fs";
import path from "path";
import crypto from "node:crypto";
import { fileURLToPath } from "url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BASE = "https://lloo099.github.io/mission717";
const siteURL = new URL(BASE);
const FORCE = process.argv.includes("--force");
// CI passes --require-og so a missing browser fails the build instead of
// silently shipping posts whose share image was never drawn.
const REQUIRE_OG = process.argv.includes("--require-og");
const OG_MANIFEST = path.join(ROOT, "assets/og/manifest.json");
const CHROME_CANDIDATES = [
  "/opt/pw-browsers/chromium-1194/chrome-linux/chrome",
  process.env.PLAYWRIGHT_CHROMIUM || "",
];

const blog = JSON.parse(fs.readFileSync(path.join(ROOT, "data/blog.json"), "utf8"));
const posts = blog.posts || [];
fs.mkdirSync(path.join(ROOT, "assets/og"), { recursive: true });
fs.mkdirSync(path.join(ROOT, "p"), { recursive: true });

const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

/* subtitles are markdown; share descriptions must not leak ** and ` (mirrors plainText in js/app.js) */
const plainText = (md) => String(md || "")
  .replace(/!\[[^\]]*\]\([^)]*\)/g, "")
  .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
  .replace(/`([^`]+)`/g, "$1")
  .replace(/\*\*([^*]+)\*\*/g, "$1")
  .replace(/\*([^*]+)\*/g, "$1")
  .replace(/\s+/g, " ")
  .trim();

/* ---------- og card template ---------- */
const mark = fs.readFileSync(path.join(ROOT, "assets/frontier/mark.svg"), "base64");
function ogHtml(post) {
  const title = esc(post.title.replace(/^Dispatch \d+ · /, ""));
  const series = esc(post.title.match(/^Dispatch \d+/)?.[0] || "技术综述");
  const date = esc(post.date || "");
  return `<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><style>
    *{box-sizing:border-box;margin:0}
    body{background:#0c0d0f;color:#f6f6f8;padding:56px 68px;width:1200px;height:630px;display:flex;flex-direction:column;font-family:"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif}
    header,footer,.brand,.series{display:flex;align-items:center}
    header,footer{justify-content:space-between}
    .brand{font-size:33px;font-weight:750;letter-spacing:1.6px}
    .brand img{margin-right:13px;width:60px}
    .brand span{color:#ff803e;margin-left:4px;letter-spacing:.2px}
    time,footer{font-size:23px;color:#b7b9be;letter-spacing:.5px}
    section{margin-block:auto}
    .series{color:#ff884c;gap:16px;font-size:25px;letter-spacing:1px;font-weight:600}
    .series:before{content:"";width:54px;height:3px;background:currentColor}
    h1{font-size:56px;line-height:1.32;letter-spacing:-1.2px;overflow-wrap:anywhere;margin-top:25px;text-wrap:balance}
    footer{border-top:1px solid #393a3e;padding-top:24px;font-size:20px}
  </style></head><body>
  <header><div class="brand"><img alt="" src="data:image/svg+xml;base64,${mark}">MISSION<span>717</span></div><time>${date}</time></header>
  <section><div class="series">${series}</div><h1>${title}</h1></section>
  <footer><span>前沿科学 &nbsp; / &nbsp; 研究通讯</span><span>${siteURL.host + siteURL.pathname}</span></footer>
  </body></html>`;
}

/* ---------- snapshot page template ---------- */
function snapshotHtml(post) {
  const id = post.id;
  const title = esc(post.title);
  const desc = esc(plainText(post.subtitle).slice(0, 280));
  const og = `${BASE}/assets/og/${id}.png?v=717`;
  const spa = `${BASE}/research.html#blog/${encodeURIComponent(id)}`;
  const self = `${BASE}/p/${id}.html`;
  return `<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${title} · mission717 研究通讯</title>
  <meta name="description" content="${desc}" />
  <link rel="canonical" href="${self}" />
  <meta property="og:type" content="article" />
  <meta property="og:site_name" content="mission717">
  <meta property="og:title" content="${title}" />
  <meta property="og:description" content="${desc}" />
  <meta property="og:url" content="${self}" />
  <meta property="og:image" content="${og}" />
  <meta name="twitter:card" content="summary_large_image" />
  <meta name="twitter:image" content="${og}" />
  <script>location.replace(${JSON.stringify(spa)});</script>
  <meta http-equiv="refresh" content="0; url=${spa}" />
  <link rel="stylesheet" href="../css/site.css">
  <style>body{max-width:760px;margin:64px auto;padding:0 22px;line-height:1.8}h1{line-height:1.3}a{color:var(--accent)}</style>
</head>
<body>
  <h1>${title}</h1>
  <p><em>${esc(post.date || "")} · NPU Frontier Dispatch · ${(post.tags || []).map(esc).join(" / ")}</em></p>
  <p>${desc}</p>
  <p><a href="${spa}">阅读全文 · mission717 研究库 →</a></p>
</body>
</html>`;
}

/* ---------- main ---------- */
const chromePath = CHROME_CANDIDATES.find((p) => p && fs.existsSync(p));
let browser = null, page = null;
if (chromePath) {
  const { chromium } = await import(path.join(ROOT, "node_modules/playwright-core/index.mjs"));
  browser = await chromium.launch({ executablePath: chromePath, args: ["--no-sandbox"] });
  page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
} else {
  console.warn("! Chromium not found — skipping og image rendering (snapshots + sitemap only)");
}

/* An og image is stale whenever the html it was drawn from changes — that covers
   edited titles/dates and edits to the card template itself, both of which used
   to leave the old png in place forever. */
let manifest = {};
try { manifest = JSON.parse(fs.readFileSync(OG_MANIFEST, "utf8")); } catch { manifest = {}; }

let rendered = 0, snapshots = 0;
const pending = [];
for (const post of posts) {
  if (!post.id) continue;
  const pngPath = path.join(ROOT, "assets/og", `${post.id}.png`);
  const html = ogHtml(post);
  const key = crypto.createHash("sha1").update(html).digest("hex").slice(0, 16);
  const missing = !fs.existsSync(pngPath);
  const changed = manifest[post.id] !== key;
  if (FORCE || missing || changed) {
    if (page) {
      await page.setContent(html, { waitUntil: "load" });
      const clipped = await page.evaluate(() => {
        const heading = document.querySelector("h1").getBoundingClientRect();
        return heading.right > 1200 || heading.bottom > document.querySelector("footer").getBoundingClientRect().top;
      });
      if (clipped) throw new Error("Share title too large: " + post.id);
      await page.screenshot({ path: pngPath });
      manifest[post.id] = key;
      rendered++;
    } else {
      pending.push(`${post.id} (${missing ? "missing" : "outdated"})`);
    }
  } else {
    manifest[post.id] = key;
  }
  fs.writeFileSync(path.join(ROOT, "p", `${post.id}.html`), snapshotHtml(post));
  snapshots++;
}
if (browser) await browser.close();
fs.writeFileSync(OG_MANIFEST, JSON.stringify(manifest, null, 2) + "\n");

/* sitemap */
const urls = [`${BASE}/`, ...["m87", "weather", "sandboxes", "research", "learn"].map(name => `${BASE}/${name}.html`), ...posts.filter((p) => p.id).map((p) => `${BASE}/p/${p.id}.html`),
  ...posts.filter((p) => p.read).map((p) => `${BASE}/${p.read}`)];
const sitemap = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n`
  + urls.map((u) => `  <url><loc>${u}</loc></url>`).join("\n") + `\n</urlset>\n`;
fs.writeFileSync(path.join(ROOT, "sitemap.xml"), sitemap);
fs.writeFileSync(path.join(ROOT, "robots.txt"), `User-agent: *\nAllow: /\nSitemap: ${BASE}/sitemap.xml\n`);

console.log(`og rendered: ${rendered}, snapshots: ${snapshots}, sitemap urls: ${urls.length}`);
if (pending.length) {
  console.error(`! ${pending.length} og image(s) missing or outdated and no browser to draw them:`);
  for (const p of pending) console.error(`    - ${p}`);
  console.error("  install playwright-core + Chromium, then re-run this script.");
  if (REQUIRE_OG) process.exit(1);
}
