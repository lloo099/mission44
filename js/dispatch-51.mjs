// All quantities here are illustrative inputs, not timing data from a device.
export function visualCost(mode) {
  const positions = (w, h) => w * h / (32 * 32);
  const full = positions(768, 1664);
  const base = mode === 0 ? full : positions(384, 832);
  const crop = mode === 2 ? positions(384, 256) : 0;
  return { full, base, crop, mib: (base + crop) * 112 / 1024 };
}

export function timing(percent, full = 900) {
  const preview = 250, retry = 1100;
  return { full, preview, extra: retry * percent / 100, threshold: (full - preview) / retry };
}

const rules = [
  ["最后时间", "总是取最后出现的时间。"],
  ["只看确认", "跳过提议，取最后明确确认的时间。"],
  ["再验撤销", "确认后若已撤销且没有新时间，先暂停并追问。"]
];

const cases = [
  { last:"确认改到 15:30", expected:"15:30", latest:"15:30" },
  { last:"16:00 可以吗？", expected:"15:30", latest:"16:00" },
  { last:"15:30 作废，待定", expected:"追问", latest:"15:30", withdrawn:true }
];

export function replay(rule) {
  return cases.map(task => {
    const action = rule === 0 ? task.latest : rule === 2 && task.withdrawn ? "追问" : "15:30";
    return { ...task, action, ok:action === task.expected };
  });
}

function band(a, b, max) {
  return `<div class="rsi-band" aria-hidden="true">
    <span class="hist" style="width:${100*a/max}%"></span>
    <span class="log" style="width:${100*b/max}%"></span>
  </div>`;
}

function visuals(mode) {
  const { full, base, crop, mib } = visualCost(mode);
  return `<div class="rsi-stat"><b>${base + crop} 个视觉位置</b><span>BF16 KV · ${mib.toFixed(2)} MiB</span></div>
    ${band(base,crop,full)}
    <div class="rsi-key"><span>全局图 ${base}</span><span>高清局部 ${crop}</span></div>
    <div class="rsi-foot">${[
      "完整画面保留了提议和确认的上下文，成本按一张对齐后的原图计算。",
      "宽高各减半，视觉位置只剩四分之一。小字中的“确认”和问号仍要单独验收。",
      "在缩略图之外再读一块原始清晰度的消息，只多占 10.50 MiB 理论 KV。裁剪区必须覆盖确认依据。"
    ][mode]}</div>`;
}

function timeline(percent, fullMs) {
  const { full, preview, extra, threshold } = timing(percent, fullMs);
  const total = preview + extra;
  const delta = full - total;
  return `<div class="rsi-label"><b>直接读高清图</b><span>${full} 毫秒</span></div>
    ${band(full,0,1350)}
    <div class="rsi-label"><b>先看缩略图</b><span>${total} 毫秒</span></div>
    ${band(preview,extra,1350)}
    <div class="rsi-key"><span>首读</span><span>平均补看开销 ${extra} 毫秒</span></div>
    <div class="rsi-stat"><b>${delta === 0 ? "两条路径耗时相同" : "按需观察" + (delta > 0 ? "节省" : "多花") + " " + Math.abs(delta) + " 毫秒"}</b></div>
    <div class="rsi-foot">两条路径同样正确时，补看率分界点为 ${(threshold*100).toFixed(1)}%。仅演算观察与判断的平均时间。</div>`;
}

function regress(mode) {
  const outcomes = replay(mode);
  const passed = outcomes.filter(t => t.ok).length;
  return `<div class="rsi-stat"><b>${passed} / ${outcomes.length} 通过</b><span>${rules[mode][1]}</span></div>
    <div class="ma-results"><b>最后一条消息</b><b>动作</b><b>验收</b>
      ${outcomes.map(t=>`<span>${t.last}</span><span>${t.action}</span><b class="${t.ok?"ma-pass":"ma-fail"}">${t.ok?"通过":"误改"}</b>`).join("")}
    </div>
    <div class="rsi-foot">共同前提：已确认 15:30。后续消息可能推翻这一前提。${passed === 3 ? "示例全过，仍需封存的新任务复验。" : "发现误改，不能采用这版技能。"}</div>`;
}

function panel(anchor, title, modes, render) {
  if (!anchor || anchor.nextElementSibling?.classList.contains("ma-demo")) return;
  const el = document.createElement("section");
  el.className = "rsi-chart ma-demo";
  el.setAttribute("aria-label",title);
  el.innerHTML = `<div class="rsi-toolbar"><b>${title}</b></div>
    <div aria-live="polite" aria-atomic="true"></div>`;
  const toolbar = el.firstElementChild;
  const update = (...args) => { el.lastElementChild.innerHTML = render(...args); };
  if (modes) {
    const choices = document.createElement("div");
    choices.setAttribute("role","group");
    choices.setAttribute("aria-label",title);
    function switchTo(index) {
      [...choices.children].forEach((b,i) => b.setAttribute("aria-pressed",String(i === index)));
      update(index);
    }
    modes.forEach((mode,i) => {
      const b = document.createElement("button");
      b.textContent = mode;
      b.type = "button";
      b.addEventListener("click", () => switchTo(i));
      choices.append(b);
    });
    toolbar.append(choices);
    switchTo(0);
  } else {
    const controls = [
      ["补看率",0,100,20,1,"%"],
      ["高清读图耗时",400,1350,900,10," 毫秒"]
    ];
    const sliders = controls.map(([name,min,max,start,step,unit]) => {
      const label = document.createElement("label");
      label.innerHTML = `${name}<input type="range" min="${min}" max="${max}" step="${step}" value="${start}" aria-label="${name}"><output></output>`;
      const slider = label.querySelector("input");
      const refresh = () => {
        label.querySelector("output").value = slider.value + unit;
        slider.setAttribute("aria-valuetext", slider.value + unit);
      };
      refresh();
      slider.addEventListener("input", () => {
        refresh();
        update(...sliders.map(s => s.valueAsNumber));
      });
      toolbar.append(label);
      return slider;
    });
    update(...sliders.map(s => s.valueAsNumber));
  }
  anchor.after(el);
}

export function mountDiagrams(article) {
  const css = new URL("../css/dispatch-51.css",import.meta.url).href;
  if (![...document.styleSheets].some(sheet=>sheet.href===css)) {
    const style = document.createElement("link");
    style.rel = "stylesheet";
    style.href = css;
    document.head.append(style);
  }
  const figureCaption = n => article.querySelector(`img[src$="/fig-${n}.svg"]`)?.closest("p,figure")?.nextElementSibling;
  const table = [...article.querySelectorAll("table")].find(t=>t.textContent.includes("视觉位置"));
  panel(table?.parentElement, "截图预算 · 理论值", ["全图","缩略图","加局部"], visuals);
  panel(figureCaption(2), "两条路径 · 假设演算", null, timeline);
  panel(figureCaption(3), "流程回放 · 构造用例", rules.map(r=>r[0]), regress);
}
