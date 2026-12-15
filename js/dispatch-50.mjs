// The article remains readable as Markdown without the interactive examples.
const art = {
  chip: `
    <defs>
    <g id="rsi-die"><rect width="17" height="16" rx="1" fill="var(--at)" stroke="var(--a)"/><path d="M5 4V12M9 4V12M13 4V12" stroke="var(--a)"/></g>
    </defs>
    <g transform="matrix(1 .23 -.52 .69 41 3)">
    <path d="M0 84H124v4H0ZM124 0l2 4v84l-2-4Z" fill="var(--side)"/>
    <rect width="124" height="84" rx="2" fill="var(--paper)"/>
    <path d="M0 14H10V25H24M0 64H15V53H24M34 0V16M50 0V16M68 0V16M85 0V16M34 69V84M50 69V84M68 69V84M85 69V84M100 27H112V16H124M100 54H114V66H124" stroke="var(--edge)"/>
    <rect x="15" y="15" width="94" height="54" rx="3" fill="var(--side)"/>
    <use href="#rsi-die" x="22" y="23"/><use href="#rsi-die" x="43" y="23"/><use href="#rsi-die" x="64" y="23"/><use href="#rsi-die" x="85" y="23"/>
    <use href="#rsi-die" x="22" y="44"/><use href="#rsi-die" x="43" y="44"/><use href="#rsi-die" x="64" y="44"/><use href="#rsi-die" x="85" y="44"/>
    </g>`,
  test: `
    <rect x="6" y="7" width="158" height="84" rx="5" fill="var(--paper)"/>
    <path d="M6 22H164M19 14H21M27 14H29M35 14H37"/>
    <text x="16" y="42" fill="var(--ink)" stroke="none" class="rsi-mono" font-size="16">$ pytest -v</text>
    <path d="M17 54l3 3 5-6m-8 14 3 3 5-6" stroke="var(--green)" stroke-width="1.6"/>
    <path d="M33 54H121M33 65H94" stroke="var(--fine)" stroke-width="3"/>
    <path d="M17 74l7 7m0-7-7 7" stroke="var(--red)" stroke-width="1.6"/>
    <path d="M33 78H141" stroke="var(--b)" stroke-width="3"/>`,
  prompt: `
    <g transform="matrix(1 .23 -.52 .67 43 8)">
    <path d="M10-9H124V62H10Z" fill="var(--side)"/>
    <path d="M5-4H119V67H5Z" fill="var(--paper)"/>
    <path d="M0 72H114v3H0ZM114 0l2 3v72l-2-3Z" fill="var(--side)"/>
    <path d="M0 0H114V72H0Z" fill="var(--paper)"/>
    <path d="M10 10H104V31H10Z" fill="var(--at)" stroke="none"/>
    <path d="M15 16H85M15 25H63" stroke="var(--a)" stroke-width="2"/>
    <path d="M10 37H104V61H10Z" fill="var(--bt)" stroke="none"/>
    <path class="rsi-lines" d="M15 43H93M15 50H80M15 57H62" stroke="var(--b)" stroke-width="2"/>
    </g>`,
  check: `
    <rect x="29" y="15" width="109" height="78" rx="4" fill="var(--side)"/>
    <rect x="34" y="10" width="109" height="78" rx="4" fill="var(--paper)"/>
    <path d="M66 6h45v9H66z" fill="var(--at)" stroke="var(--a)"/>
    <path d="M48 31l4 4 9-10m-13 25 4 4 9-10" stroke="var(--green)" stroke-width="2"/>
    <path d="M48 65l11 11m0-11L48 76" stroke="var(--red)" stroke-width="2"/>
    <path d="M71 31h59m-59 19h47" stroke="var(--fine)" stroke-width="4"/>
    <path d="M71 70h55" stroke="var(--b)" stroke-width="4"/>`,
  data: `
    <path d="M19 24v48a43 14 0 0 0 86 0V24" fill="var(--at)"/>
    <ellipse cx="62" cy="24" rx="43" ry="14" fill="var(--paper)"/>
    <path d="M19 40a43 14 0 0 0 86 0M19 56a43 14 0 0 0 86 0" stroke="var(--a)"/>
    <path d="M34 40v4m6-2v4m-6 10v4m6-2v4m-6 10v4m6-2v4" stroke="var(--a)" stroke-width="2"/>
    <path d="M90 37h47l14 14v40H90z" fill="var(--paper)"/>
    <path d="M137 37v14h14M101 55h23m-23 9h38m-38 9h32m-32 9h17" stroke="var(--b)" stroke-width="2"/>`,
  student: `
    <path d="M34 22h109a5 5 0 0 1 5 5v59H29V27a5 5 0 0 1 5-5Z" fill="var(--side)"/>
    <path d="M22 77V17a6 6 0 0 1 6-6h106a6 6 0 0 1 6 6v60z" fill="var(--paper)"/>
    <path d="M22 25h118M34 18h2m6 0h2m6 0h2"/>
    <path d="M34 61l19-4 16 9 17-12 16 2 25-17" stroke="var(--a)" stroke-width="2"/>
    <path d="M34 68l19-6 16-13 17 4 16-11 25-8" stroke="var(--b)" stroke-width="2"/>
    <path d="M16 77h130l-6 5H22z" fill="var(--side)"/>`
};

const fmt = n => n.toLocaleString("en-US");
function flow(nodes) {
  return `<div class="rsi-flow">${nodes.map(([name, title, detail]) => `
    <div class="rsi-object">
      <svg viewBox="0 0 170 97" aria-hidden="true" fill="none" stroke="var(--edge)">${art[name]}</svg>
      <div><b>${title}</b><span>${detail}</span></div>
    </div>`).join('<span class="rsi-wire" aria-hidden="true"></span>')}</div>`;
}

function band(parts, max) {
  return `<div class="rsi-band" aria-hidden="true">${parts.map(([style, n]) =>
    `<span class="${style}" style="width:${100*n/max}%"></span>`).join("")}</div>`;
}

function prompt(short) {
  const history = 195 + 21, tool = short ? 37 : 1427;
  const total = history + 6 + tool + 7;
  const hit = Math.floor(history / 16) * 16;
  const max = history + 6 + 1427 + 7;
  return `
    <div class="rsi-stat"><b>${fmt(total)} 个 Token</b><span>INT32 输入 ${fmt(4*total)} B · BF16 KV ${total/4} MiB</span></div>
    ${band([["hist",history],["tag",6],["log",tool],["tag",7]],max)}
    <div class="rsi-key"><span>历史 ${history}</span><span>工具返回 ${fmt(tool)}</span><span>新增模板 13</span></div>
    <div class="rsi-row"><span>题目和工具定义 + 模型动作</span><b>195 + 21</b></div>
    <div class="rsi-row"><span>${short ? "失败详情与汇总，原日志另存" : "100 行通过记录、失败详情与汇总"}</span><b>${fmt(tool)}</b></div>
    <div class="rsi-row"><span>工具消息开头 + 结尾与续写标记</span><b>6 + 7</b></div>
    <div class="rsi-label"><b>实际要重新计算多少？</b><span>每块 16 个 Token</span></div>
    <div class="rsi-label"><span>没有缓存</span><b>计算 ${fmt(total)}</b></div>
    ${band([["work",total]],max)}
    <div class="rsi-label"><span>命中 13 块</span><b>复用 ${hit} · 计算 ${fmt(total-hit)}</b></div>
    ${band([["reuse",hit],["work",total-hit]],max)}
    <div class="rsi-foot">满条均为 ${fmt(max)} 个 Token。斜线表示复用，灰色表示计算。历史末尾不足一块的 8 个 Token 也要重算。</div>`;
}

function rewards(strict) {
  const scores = [0,0,...Array(4).fill(strict ? 0 : 1),1,1];
  const sum = scores.reduce((a,b) => a+b);
  const reward = scores[2], others = sum - reward, numerator = 7*reward - others;
  return `
    <div class="rsi-stat"><b>${sum} / 8 通过</b><span>误奖 ${sum-2} 份 · 正确修复 2 份</span></div>
    <div class="rsi-group">
      <span>未修好</span><span>只支持新版</span><span>兼容两版</span>
      ${scores.map((score, i) => `<div class="${score ? "yes" : "no"} ${i === 2 ? "target" : ""}"><small>${String.fromCharCode(65+i)}</small>${score}</div>`).join("")}
    </div>
    <div class="rsi-label"><b>盯住补丁 C</b><span>把 30 秒当成 30 毫秒</span></div>
    <div class="rsi-math"><span>自身奖励 <b>${reward}</b></span> − <span>其余均值 <b>${others}/7</b></span> = <strong>${numerator>0?"+":"−"}${Math.abs(numerator)}/7</strong></div>
    <div class="rsi-scale" aria-hidden="true"><span class="${strict ? "minus" : "plus"}" style="width:${50*Math.abs(numerator)/7}%"></span></div>
    <div class="rsi-ends"><span>−1　抑制</span><span>0</span><span>鼓励　+1</span></div>
    <div class="rsi-foot">${strict ? "补测旧接口后，C 的奖励变成 0，只有 G、H 仍得 1 分。错解的相对优势转负。" : "旧测试只检查新版。C 虽然破坏了旧接口，却和真正兼容的 G、H 一样得到正向信号。"}</div>`;
}

function scheduling(mode) {
  const jobs = { A:2, B:10, C:4, D:4, wait:8 };
  const layouts = [
    [["A","wait","C"],["B","D"]],
    [["A","C","D"],["B"]],
    [["A","D"],["C"]]
  ];
  const lanes = layouts[mode];
  const total = Math.max(...lanes.map(lane => lane.reduce((n, j) => n + jobs[j],0)));
  const done = lanes.flat().filter(j => j !== "wait").length;
  const verdict = [
    "A 做完后，槽 1 要等 B 整整 8 分钟，C 和 D 才能启动。",
    "槽 1 在 B 运行期间完成 C 和 D。相同 4 道题，总耗时少了 4 分钟。",
    "从清单中删掉了耗时最长的 B。6 分钟只是剩余 3 题的耗时，不能计作提速。"
  ];
  return `
    <div class="rsi-stat"><b>${total} 分钟</b><span>交付 ${done} / 4 题 · ${done === 4 ? "任务完整" : "缺少 B"}</span></div>
    <div class="rsi-axis"><span>0</span><span>2</span><span>4</span><span>6</span><span>8</span><span>10</span><span>12</span><span>14</span></div>
    ${lanes.map((lane, i) => `<div class="rsi-lane"><b>槽 ${i+1}</b><div>${lane.map(j =>
      `<span class="job-${j}" style="width:${100*jobs[j]/14}%">${j === "wait" ? "等 B" : j}</span>`).join("")}</div></div>`).join("")}
    <div class="rsi-label"><span>A 2 分 · B 10 分 · C 4 分 · D 4 分</span><b>${["等待 8 分","无需等待","漏题"][mode]}</b></div>
    <div class="rsi-foot">${verdict[mode]}</div>`;
}

function forecast(mode) {
  const routes = [
    {
      path:[["prompt","高分错解","只照顾新版"],["check","补一条测试","30 秒应为 30,000 毫秒"],["data","留下判分规则","回放历史补丁"]],
      fixed:"同一批正确与错误补丁",
      test:"少放过多少错解？有没有误杀其他正确写法？",
      stop:"测试只认参考补丁的写法，换种实现就判错。"
    },
    {
      path:[["data","归纳易错点","旧接口兼容性"],["prompt","生成新课程","重试、缓存、过期时间"],["student","训练两个学生","比较陌生仓库表现"]],
      fixed:"相同起点、相同总卡时，包含出题和筛选",
      test:"隔离训练仓库后，新课程能否连续两轮教出更好的学生？",
      stop:"只有练过的项目涨分，或者提升完全来自更多尝试。"
    },
    {
      path:[["check","确认知识缺口","排除工具与提示问题"],["data","改语料配比","增加版本迁移样本"],["student","小模型对照","再做跨规模复验"]],
      fixed:"相同预训练 Token 数、算力和后训练配方",
      test:"跨领域仍有迁移吗？规模放大后还有净收益吗？",
      stop:"只在小模型有效，或代码进步抵不过其他能力退化。"
    }
  ];
  const r = routes[mode];
  return `${flow(r.path)}
    <div class="rsi-plan"><b>固定条件</b><span>${r.fixed}</span>
    <b>验收问题</b><span>${r.test}</span>
    <b>反面证据</b><span>${r.stop}</span></div>`;
}

const diagrams = [
  {
    title:"一行报错，怎样进入下一轮 Prompt？", label:"下一轮输入 · 模拟日志分词", modes:["完整日志","仅失败与汇总"],
    intro: flow([["chip","第 1 轮 · NPU","题目与工具定义，195 个 Token"],["test","沙箱 · CPU","100 项通过，1 项失败"],["prompt","Agent 循环 · CPU","拼接历史与工具返回"]]),
    render:prompt
  },
  {
    title:"只加一条测试，为什么错解的训练信号会反转？", label:"判分回放 · 假设案例", modes:["只验新版","新旧都验"], render:rewards
  },
  {
    title:"调度加速了，还是少做了一道慢题？", label:"双槽时序 · 简化演算", modes:["整批等待","滚动补位","跳过慢题"], render:scheduling
  },
  {
    title:"未来 1 至 5 年，哪一步最可能改变训练方式？", label:"研究路线 · 本站推演", modes:["1 年内","1 至 3 年","3 至 5 年"], render:forecast
  }
];

export function mountDiagrams(article) {
  const css = new URL("../css/dispatch-50.css", import.meta.url).href;
  if (!document.querySelector(`link[href="${css}"]`)) {
    const link = document.createElement("link");
    link.rel = "stylesheet";
    link.href = css;
    document.head.append(link);
  }
  // The standalone reader prefixes each h2 with its section number.
  const headings = [...article.querySelectorAll("h2,h3")];
  for (const {title, label, modes, intro, render} of diagrams) {
    const heading = headings.find(h => h.textContent.trim().endsWith(title));
    const anchor = heading?.nextElementSibling;
    if (!anchor || anchor.nextElementSibling?.classList.contains("rsi-chart")) continue;
    const chart = document.createElement("section");
    chart.className = "rsi-chart";
    chart.setAttribute("aria-label", title);
    chart.innerHTML = `${intro || ""}
      <div class="rsi-toolbar"><b>${label}</b>
        <div role="group" aria-label="${label}">${modes.map(m => `<button type="button">${m}</button>`).join("")}</div>
      </div>
      <div aria-live="polite" aria-atomic="true"></div>`;
    const buttons = [...chart.querySelectorAll("button")];
    function select(mode) {
      buttons.forEach((b,i) => b.setAttribute("aria-pressed", String(i === mode)));
      const lines = chart.querySelector(".rsi-lines");
      if (lines) lines.setAttribute("d", mode ? "M15 43H68" : "M15 43H93M15 50H80M15 57H62");
      chart.lastElementChild.innerHTML = render(mode);
    }
    buttons.forEach((b,i) => b.addEventListener("click", () => select(i)));
    select(0);
    anchor.after(chart);
  }
}
