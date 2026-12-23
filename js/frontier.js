(() => {
  'use strict';
  const $ = sel => document.querySelector(sel);
  const $$ = sel => Array.from(document.querySelectorAll(sel));
  const page = document.body.dataset.page;
  const home = page === 'home';
  const base = home ? '' : 'index.html';
  const paths = {
    arrow:'M4 12h16m-7-7 7 7-7 7',
    back:'M20 12H4m7 7-7-7 7-7',
    out:'M5 19 19 5M6 5h13v13',
    up:'M5 15l7-7 7 7',
    find:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5',
    save:'M5.5 4.5A1.5 1.5 0 0 1 7 3h10a1.5 1.5 0 0 1 1.5 1.5V21L12 16.5 5.5 21Z',
    close:'M5 5l14 14M5 19 19 5',
    menu:'M3 7h18M3 17h18',
    reset:'M3 10a9 9 0 1 1 1 7M3 4v6h6',
    timer:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2',
  };
  const icon = key => `<svg class="icon" viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="${paths[key]}"/></svg>`;
  const escape = str => String(str).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
  const labs = [
    { id:'npu', field:'计算硬件', label:'NPU', title:'一枚 NPU 如何完成矩阵乘法？', art:'chip', href:'research.html#arch', keywords:'昇腾 Ascend Da Vinci 架构 AI 芯片', note:'跟随一块数据，穿过内存、缓存与计算单元。' },
    { id:'weather', field:'地球科学', label:'GenCast', title:'AI 为什么要预报 50 次天气？', art:'storm', href:'weather.html', keywords:'台风 集合 概率 风速 风险 人工智能', note:'改变风速阈值，读懂集合预报中的不确定性。' },
    { id:'sandboxes', field:'人工智能', label:'DSec', title:'38 万个沙箱，要配多少个 CPU 核？', art:'compute', href:'sandboxes.html', keywords:'DeepSeek 计算 调度 agent 智能体 CPU 超分配', note:'调节忙碌时间，看错峰运行能省下多少算力。' },
    { id:'m87', field:'天体物理', label:'EHT', title:'给黑洞拍照，为何要用整个地球？', art:'bh', href:'m87.html', keywords:'M87* 望远镜 成像 采样 基线 天文学 宇宙', note:'用不同的观测方向，从稀疏信号重建一圈光。' },
    { id:'mobile', field:'端侧智能', label:'Agent', title:'手机智能体何时该多看一眼？', art:'phone', href:'reads/dispatch-51-hardware-aware-mobile-agents.html', keywords:'手机 端侧 AI 视觉', note:'改变重试概率，比较高清截图和缩略图的开销。' },
    { id:'learn', field:'强化学习', label:'RSI', title:'一条失败的测试怎样变成训练数据？', art:'learning', href:'reads/dispatch-50-agent-rsi.html', keywords:'DeepSeek 训练 RSI 奖励', note:'走完构题、解题与复核，检查奖励如何影响学习。' },
  ];
  const sections = [
    ['overview','研究看板与模型对比'],['rl','大模型强化学习 RL'],['agentic','AI 智能体 Agentic RL'],
    ['ascend','昇腾与 NPU'],['modeling','模型架构'],['live','论文追踪 arXiv'],
    ['ideas','研究选题'],['timeline','研究时间线'],['blog','研究通讯与知识地图']
  ].map(([id,title])=>({id:`cat-${id}`,title,href:`research.html#${id}`,field:'研究库'}));

  $('.bar').insertAdjacentHTML('beforeend',`
    <nav id="main-nav" aria-label="主导航">
      <a href="index.html" ${home?'aria-current="page"':''}>首页</a>
      <a href="${base}#labs" ${home?'':'aria-current="page"'}>互动实验室</a>
      <a href="${base}#dispatches">研究通讯</a>
      <a href="research.html#overview">研究库 ${icon('out')}</a>
    </nav>
    <div class="tools">
      <button id="find" aria-label="搜索专题与文章" title="搜索 (/)">${icon('find')}<kbd>/</kbd></button>
      <button id="saved" aria-label="我的收藏">${icon('save')}<span>我的收藏</span></button>
      <button id="nav-toggle" aria-label="展开导航" aria-expanded="false" aria-controls="main-nav">${icon('menu')}</button>
    </div>`);
  for (const el of $$('[data-icon]')) el.outerHTML = icon(el.dataset.icon);
  const toggleMenu = open => {
    $('#main-nav').classList.toggle('show',open);
    const btn = $('#nav-toggle');
    btn.setAttribute('aria-expanded',String(open));
    btn.setAttribute('aria-label',open?'收起导航':'展开导航');
    btn.innerHTML = icon(open?'close':'menu');
  };
  $('#nav-toggle').onclick = () => toggleMenu(!$('#main-nav').classList.contains('show'));
  document.addEventListener('click',e=>{
    if (!e.target.closest('#nav-toggle') && $('#main-nav').classList.contains('show')) toggleMenu(false);
  });

  const storeKey = 'mission44.library.v1';
  let saved = new Set();
  try {
    const values = JSON.parse(localStorage.getItem(storeKey));
    if(Array.isArray(values)) saved = new Set(values.filter(id=>typeof id==='string'));
  } catch { /* This window can still use in-memory bookmarks. */ }
  const mark = item => `<button type="button" class="bookmark" data-save="${escape(item.id)}" aria-pressed="${saved.has(item.id)}" aria-label="收藏 ${escape(item.title)}" title="收藏或取消收藏">${icon('save')}</button>`;
  document.body.insertAdjacentHTML('beforeend',`
    <dialog class="finder" aria-labelledby="finder-heading">
      <div class="dialog-bar"><h2 id="finder-heading"></h2><button id="close" aria-label="关闭">${icon('close')}</button></div>
      <label class="query">${icon('find')}<input type="search" placeholder="搜索实验、研究通讯、研究库…" aria-label="搜索关键词"></label>
      <p class="dialog-info" role="status"></p>
      <div id="matches"></div>
    </dialog>
    <div id="toast" role="status"></div>`);
  const dialog = $('.finder');
  const input = $('.query input');
  let posts = [], waiting=true, partial=false, mode, toastTimer;
  const dialogRow = item => `<div class="result"><a href="${escape(item.href)}"><small>${escape(item.field)}</small><span>${escape(item.title)}</span></a>${mark(item)}</div>`;
  function renderDialog() {
    if (!dialog.open) return;
    const all = [...labs, ...posts, ...sections];
    const query = input.value.trim().toLowerCase();
    const bookmarks = mode === 'saved';
    const matches = bookmarks
      ? [...saved].reverse().map(id=>all.find(item=>item.id===id)).filter(Boolean)
      : all.filter(item=>[item.title,item.field,item.keywords,item.label].join(' ').toLowerCase().includes(query));
    const hint = bookmarks ? '收藏保存在此浏览器中' : '可搜索实验、通讯标题、标签和研究栏目';
    $('.dialog-info').textContent = `${matches.length} 项  ·  ${waiting?'正在加载文章目录…':partial?'文章目录暂时不可用，请打开研究库查看':hint}`;
    $('#matches').innerHTML = matches.map(dialogRow).join('') || `<p class="empty">${bookmarks?'还没有收藏。点击书签图标即可保存。':'没有找到相关内容。试试「NPU」或「黑洞」。'}</p>`;
  }
  function openDialog(which) {
    toggleMenu(false);
    mode=which;
    input.value='';
    $('.query').hidden = which !=='find';
    $('#finder-heading').textContent = which==='find'?'搜索':'我的收藏';
    dialog.showModal();
    renderDialog();
    $('#matches').scrollTop=0;
    (which==='find'?input:$('#close')).focus();
    if(!home && !posts.length) loadPosts();
  }
  $('#find').onclick = ()=>openDialog('find');
  $('#saved').onclick = ()=>openDialog('saved');
  $('#close').onclick = ()=>dialog.close();
  input.oninput = renderDialog;
  input.onkeydown = e=>{
    if(e.key==='Enter' && !e.isComposing) $('#matches a')?.click();
  };
  dialog.addEventListener('click',e=>{
    if (e.target === dialog) {
      const b=dialog.getBoundingClientRect();
      if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom) dialog.close();
    }
    if(e.target.closest('a')) dialog.close();
  });
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'){
      toggleMenu(false);
      if(dialog.open && !e.isComposing){ e.preventDefault(); dialog.close(); }
    }
    if(e.key==='/' && !dialog.open && !e.metaKey && !e.ctrlKey && !e.altKey && !e.target.matches('input,textarea,[contenteditable]')){
      e.preventDefault(); openDialog('find');
    }
  });
  document.addEventListener('click',e=>{
    const btn=e.target.closest('[data-save]');
    if(!btn) return;
    const id=btn.dataset.save;
    if(saved.has(id)) saved.delete(id); else saved.add(id);
    let message=saved.has(id)?'已加入我的收藏':'已取消收藏';
    try { localStorage.setItem(storeKey, JSON.stringify([...saved])); }
    catch { message+=' · 仅本页有效'; }
    for (const b of $$('[data-save]')) b.setAttribute('aria-pressed',String(saved.has(b.dataset.save)));
    if(dialog.open) {
      if(mode==='saved') {
        renderDialog();
        ($('#matches button')||$('#close')).focus();
      }
      return;
    }
    $('#toast').textContent=message;
    $('#toast').classList.add('show');
    clearTimeout(toastTimer);
    toastTimer=setTimeout(()=>$('#toast').classList.remove('show'),1800);
  });

  async function loadPosts() {
    try {
      const res = await fetch('data/blog.json',{signal:AbortSignal.timeout(8000)});
      if(!res.ok) throw Error('Catalog unavailable');
      partial=false;
      const catalog = await res.json();
      posts=catalog.posts.filter(p=>/^[a-zA-Z0-9_-]+$/.test(p.id)).map(p=>({
        id:p.id, title:p.title.replace(/^Dispatch \d+ · /,''), field:p.title.match(/^Dispatch \d+/)?.[0]||'技术综述',
        href:p.read===`reads/${p.id}.html`?p.read:`research.html#blog/${p.id}`,
        date:p.date,keywords:(p.tags||[]).join(' ')
      }));
    } catch { partial=true; }
    waiting=false;
    if (home) {
      $('#papers').innerHTML=posts.slice(0,5).map(p=>`<div class="dispatch"><a href="${p.href}"><small>${escape(p.field)}</small><strong>${escape(p.title)}</strong><time>${escape(p.date)}</time></a>${mark(p)}</div>`).join('') ||
        `<p>暂时未载入通讯目录。<a href="research.html#blog">查看研究通讯 →</a></p>`;
    }
    renderDialog();
  }
  if (!home) {
    const current=labs.find(item=>item.id===page);
    if(current) $('.lab-nav').insertAdjacentHTML('beforeend',mark(current));
    return;
  }

  const covers=[
    ['m87','给黑洞拍照，','为何要用整个地球？',$('#deck').textContent,'M87*','https://arxiv.org/abs/1906.11238'],
    ['weather','同一场风暴，','为何要预报 50 次？','一条路径只能告诉我们一种可能。改变风速阈值，看看 50 份预报能告诉我们什么。','GenCast','https://www.nature.com/articles/s41586-024-08252-9'],
    ['sandboxes','38 万个沙箱，','要配多少个 CPU 核？','智能体等待模型回复时，沙箱还在，CPU 却可能闲着。改变繁忙时段的重叠程度，看看峰值怎样变化。','DSec','https://arxiv.org/abs/2609.22978'],
  ];
  let slide=0;
  $('#steps').innerHTML=covers.map(([id,a,b],i)=>`<button aria-label="${a+b}" aria-pressed="${i===0}"></button>`).join('');
  function selectSlide(i) {
    slide=(i+covers.length)%covers.length;
    const [id,a,b,deck,label,url]=covers[slide];
    const item=labs.find(l=>l.id===id);
    $('#cover-image source').srcset=`assets/frontier/${item.art}-sm.webp`;
    $('#cover-image img').src=`assets/frontier/${item.art}.webp`;
    $('.cover').dataset.topic=id;
    $('#field').textContent=item.field;
    $('#headline').replaceChildren(a,document.createElement('br'),b);
    $('#deck').textContent=deck;
    $('#art-name').textContent=label;
    $('#start').href=item.href;
    $('#paper').href=url;
    $('#ordinal').textContent=String(slide+1).padStart(2,'0');
    $$('#steps button').forEach((b,j)=>b.setAttribute('aria-pressed',String(slide===j)));
  }
  $('#prev').onclick=()=>selectSlide(slide-1);
  $('#next').onclick=()=>selectSlide(slide+1);
  $$('#steps button').forEach((btn,i)=>btn.onclick=()=>selectSlide(i));
  $('.cover').addEventListener('keydown',e=>{
    if(e.key==='ArrowLeft'||e.key==='ArrowRight') selectSlide(slide+(e.key==='ArrowLeft'?-1:1));
  });
  let touch;
  $('.cover').addEventListener('touchstart',e=>{ touch=e.touches[0]; },{passive:true});
  $('.cover').addEventListener('touchend',e=>{
    if(!touch || e.touches.length) return;
    const end=e.changedTouches[0], dx=touch.clientX-end.clientX;
    if(Math.abs(dx)>70 && Math.abs(dx)>Math.abs(touch.clientY-end.clientY)*2) selectSlide(slide+Math.sign(dx));
    touch=null;
  },{passive:true});

  const cards = $('#lab-cards');
  function renderLabs(expanded) {
    cards.innerHTML=labs.slice(0,expanded?labs.length:3).map(item=>`
      <article class="lab-card">
        <a href="${item.href}">
          <div class="tile"><img src="assets/frontier/${item.art}-sm.webp" width="920" height="460" alt="" loading="lazy"></div>
          <div class="meta">${item.field} <span>${item.label}</span></div>
          <h3>${item.title}</h3><p>${item.note}</p>
        </a>${mark(item)}
      </article>`).join('');
    $('#all-labs').setAttribute('aria-expanded',String(expanded));
    $('#all-labs').innerHTML=expanded?`收起 ${icon('up')}`:`全部实验 ${icon('arrow')}`;
  }
  $('#all-labs').onclick=()=>renderLabs($('#all-labs').getAttribute('aria-expanded')!=='true');
  renderLabs(false);
  loadPosts();
})();
