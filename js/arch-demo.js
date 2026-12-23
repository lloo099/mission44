/* Independent of the dashboard feeds. Load the diagrams and catalogue only on the architecture tab. */
(() => {
  const $=s=>document.querySelector(s);
  const app=$('#arch'),body=$('#arch-body'),atlas=$('#chip-atlas');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const icons={
    prev:'<path d="M6 5v14M19 5 9 12l10 7z"/>',next:'<path d="M18 5v14M5 5l10 7-10 7z"/>',
    play:'<path fill="currentColor" d="M6 4v16l13-8Z"/>',pause:'<path stroke-width="4" d="M8 5v14M16 5v14"/>',
    full:'<path d="M9 4H4v5M15 4h5v5M4 15v5h5M20 15v5h-5"/>',
    close:'<path d="M5 5l14 14M19 5 5 19"/>',out:'<path d="M6 18 18 6M7 6h11v11"/>',
    down:'<path d="m5 9 7 7 7-7"/>',search:'<circle cx="10" cy="10" r="7"/><path d="m16 16 5 5"/>',
    link:'<path d="m9 15 6-6M8 10l-3 3a4.2 4.2 0 0 0 6 6l3-3M16 14l3-3a4.2 4.2 0 0 0-6-6l-3 3"/>'
  };
  const icon=key=>`<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${icons[key]}</svg>`;
  const escape=s=>String(s).replace(/[&<>"']/g,k=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[k]));
  const pad=n=>String(n).padStart(2,'0');
  const external=(label,url)=>`<a href="${escape(url)}" target="_blank" rel="noopener noreferrer">${escape(label)} ${icon('out')}</a>`;
  const route=hash=>history.replaceState(null,'','#arch/'+hash);
  const readyTop=()=>window.scrollTo({top:0,behavior:'instant'});
  let diagrams,profiles,view,selected='a2',lastCore='a2',index=0,playing=!reduced.matches;
  let speed=1,elapsed=0,frame,last=0,inView=false,started=false;
  const current=()=>profiles[selected];
  const steps=()=>current().steps;
  const scrollAtlas=()=>atlas.scrollIntoView({block:'start',behavior:reduced.matches?'instant':'smooth'});
  const sourceButton=(label,id)=>`<button class="to-record" data-record="${id}">${label} ↓</button>`;
  function syncPlayer(){
    cancelAnimationFrame(frame);last=0;
    const run=playing && view!=='rl' && !app.hidden && inView && !document.hidden;
    body.classList.toggle('in-play',run);
    const play=$('#arch-play');
    if(play){
      play.innerHTML=icon(playing?'pause':'play');
      play.title=playing?'暂停':'播放';
      play.setAttribute('aria-label',play.title);
    }
    if(run)frame=requestAnimationFrame(tick);
  }
  function tick(now){
    if(last)elapsed+=(now-last)*speed;
    last=now;
    if(elapsed>=6500)showStep(index+1);
    body.style.setProperty('--elapsed',elapsed/6500);
    frame=requestAnimationFrame(tick);
  }
  // A small exact dot product connects the data path to a numerical result.
  let cell=1;
  function showProduct(){
    const root=$('#dot-product');
    if(!root)return;
    const a=[1,2,-1,3],b=[2,1,1,-2],x=cell%2,y=Math.floor(cell/2);
    const product=a.map((_,i)=>a[i-i%2]*b[i%2]+a[i-i%2+1]*b[i%2+2]);
    const activated=(selected==='a2'||selected==='atlas')&&index>=5;
    const array=(values,highlight,buttons=false)=>`<div class="tiny-matrix">${values.map((v,i)=>{
      const val=buttons&&activated?Math.max(0,v):v;
      const cls=highlight(i)?'chosen':'';
      return buttons?`<button data-cell="${i}" class="${cls}" aria-pressed="${!!cls}" aria-label="输出第 ${1+Math.floor(i/2)} 行第 ${1+i%2} 列，${val}">${val}</button>`:`<span class="${cls}">${val}</span>`;
    }).join('')}</div>`;
    const num=v=>v<0?'('+v+')':v;
    root.innerHTML=`<div class="mini-formula">
      ${array(a,i=>Math.floor(i/2)===y)} × ${array(b,i=>i%2===x)} ${activated?'→':'='} ${array(product,i=>i===cell,true)}
      </div><div class="mini-eq">${activated?`ReLU(${product[cell]}) = ${Math.max(0,product[cell])}`:
      `${a[y*2]} × ${num(b[x])} + ${num(a[y*2+1])} × ${num(b[x+2])} = ${product[cell]}`}</div>`;
  }
  function showStep(n,manual=false){
    index=(n+steps().length)%steps().length;
    elapsed=0;
    body.style.setProperty('--elapsed',0);
    const s=steps()[index];
    const lines=s.parts.slice(1).map((b,i)=>s.parts[i]+'-'+b);
    for(const el of body.querySelectorAll('[data-part]'))el.classList.toggle('lit',s.parts.includes(+el.dataset.part));
    for(const el of body.querySelectorAll('[data-line]'))el.classList.toggle('lit',lines.includes(el.dataset.line));
    for(const el of body.querySelectorAll('[data-step]')){
      el.setAttribute('aria-current',+el.dataset.step===index?'step':'false');
      el.classList.toggle('done',+el.dataset.step<index);
    }
    $('#arch-narr').innerHTML=`<div class="step-no">STEP ${pad(index+1)} <span>/ ${pad(steps().length)}</span></div>
      <h3>${s.title}</h3><div class="data-route">${s.route}</div><p>${s.body}</p>`;
    showProduct();
    if(manual){playing=false;syncPlayer();route(selected+'/'+(index+1));}
  }
  function choosePart(el){
    const part=+el.dataset.part;
    const found=part===0?0:steps().findIndex(s=>s.parts.slice(1).includes(part));
    showStep(found>=0?found:steps().findIndex(s=>s.parts.includes(part)),true);
  }
  function render(mode,which=lastCore,n=0){
    view=mode;
    for(const b of app.querySelectorAll('[data-view]'))b.setAttribute('aria-pressed',b.dataset.view===view);
    if(view==='rl'){syncPlayer();renderMemory();return;}
    selected=view==='chip'?'cloud':which;
    if(view==='core')lastCore=selected;
    const p=current(),isCore=view==='core';
    const picker=`<label class="core-choice"><select id="core-select" aria-label="选择演示架构">
      ${Object.entries(profiles).filter(([k])=>k!=='cloud').map(([k,v])=>`<option value="${k}" ${k===selected?'selected':''}>${v.name} · ${v.tag}</option>`).join('')}
      </select>${icon('down')}</label>`;
    body.innerHTML=`<div class="sim-main">
      <div class="sim-visual">
        <div class="visual-tools">${isCore?picker:'<strong>CloudMatrix384 · MoE 推理</strong>'}
          <button id="expand-chip" class="sim-tool" aria-label="放大演示" title="放大演示">${icon('full')}</button>
        </div>
        <div class="die-frame">${isCore?diagrams.coreDiagram(p.names):diagrams.networkDiagram()}</div>
        <div class="sim-caption"><span><i></i>${isCore?'计算数据流':'逻辑通信路径'}</span><span>${isCore?'逻辑示意图':'资源分组示意'} · 点击部件查看步骤</span></div>
      </div>
      <div class="sim-side">
        <div id="arch-narr" aria-live="off"></div>
        ${isCore?`<details class="dot-box" ${matchMedia('(min-width:1120px) and (min-height:850px)').matches?'open':''}><summary>矩阵算例 · 选择输出格</summary><div id="dot-product"></div></details>`:''}
        <div class="sim-links">${sourceButton('架构解析',p.chip)}${external(p.source,p.url)}</div>
      </div>
    </div>
    <div class="sim-controls">
      <div class="sim-transport">
        <button id="arch-prev" aria-label="上一步" title="上一步">${icon('prev')}</button>
        <button id="arch-play"></button>
        <button id="arch-next" aria-label="下一步" title="下一步">${icon('next')}</button>
      </div>
      <div class="sim-track" aria-label="切换步骤">${steps().map((s,i)=>`<button data-step="${i}" aria-label="第 ${i+1} 步，${s.title}"><i></i><span>${s.label}</span></button>`).join('')}</div>
      <label class="sim-rate"><select id="arch-speed" aria-label="播放速度">${[.5,.75,1,1.25,1.5,2].map(v=>`<option value="${v}" ${speed===v?'selected':''}>${v}×</option>`).join('')}</select>${icon('down')}</label>
    </div>`;
    showStep(n);
    syncPlayer();
  }
  function expand(on){
    body.classList.toggle('enlarged',on);
    document.body.classList.toggle('chip-open',on);
    for(const el of document.querySelectorAll('body > header,body > .research-top,body > footer,.lab-title,#chip-atlas'))el.inert=on;
    const btn=$('#expand-chip');
    if(btn){btn.innerHTML=icon(on?'close':'full');btn.title=on?'退出放大':'放大演示';btn.setAttribute('aria-label',btn.title);btn.focus({preventScroll:true});}
    if(on)body.scrollTop=0;
  }
  function handleAction(e){
    const part=e.target.closest('[data-part]');
    if(part){choosePart(part);return;}
    const b=e.target.closest('button');if(!b)return;
    if(b.dataset.view){
      if(view===b.dataset.view)return;
      render(b.dataset.view);route(view==='rl'?'rl':selected);
    }
    if(b.dataset.step!==undefined)showStep(+b.dataset.step,true);
    if(b.dataset.cell!==undefined){
      cell=+b.dataset.cell;
      playing=false;syncPlayer();showProduct();
      $('[data-cell="'+cell+'"]').focus({preventScroll:true});
    }
    if(b.dataset.record){
      if(body.classList.contains('enlarged'))expand(false);
      setPair(b.dataset.record,undefined,true);
    }
    switch(b.id){
      case 'arch-play':playing=!playing;syncPlayer();route(selected+(playing?'':'/'+(index+1)));break;
      case 'arch-next':showStep(index+1,true);break;
      case 'arch-prev':showStep(index-1,true);break;
      case 'expand-chip':expand(!body.classList.contains('enlarged'));break;
      case 'atlas-jump':scrollAtlas();break;
      case 'mem-reset':renderMemory();break;
    }
  }
  function handleKey(e){
    const part=e.target.closest('[data-part]');
    if(part && (e.key==='Enter'||e.key===' ')){e.preventDefault();choosePart(part);}
    if(e.key==='Escape' && body.classList.contains('enlarged'))expand(false);
    if((e.key==='ArrowRight'||e.key==='ArrowLeft') && view!=='rl' && !e.target.closest('select')){
      e.preventDefault();showStep(index+(e.key==='ArrowRight'?1:-1),true);
    }
  }
  function changeControl(e){
    if(e.target.id==='core-select'){
      const bothAscend=['a2','atlas'].includes(selected)&&['a2','atlas'].includes(e.target.value);
      const n=bothAscend?index:0;
      render('core',e.target.value,n);route(selected+(playing?'':'/'+(n+1)));
      $('#core-select').focus({preventScroll:true});
    }
    if(e.target.id==='arch-speed'){
      speed=Number(e.target.value);body.style.setProperty('--pulse-time',1/speed+'s');
    }
  }

  function renderMemory(){
    body.innerHTML=`<div class="mem-lab">
      <div class="mem-knobs"><div class="step-no">RL · MEMORY</div><h3>生成与训练共用一张卡</h3>
        ${[['cap','显存容量',16,192,64],['weights','常驻权重',1,96,18],['kv','生成缓存',0,96,28],['train','训练额外占用',0,96,34]].map(([id,name,min,max,val])=>`<label>${name}<output for="mem-${id}"></output><input type="range" id="mem-${id}" min="${min}" max="${max}" value="${val}"></label>`).join('')}
        <button class="reset-mem" id="mem-reset">重置参数</button>
      </div>
      <div class="mem-charts">
        <div class="mem-legend"><span>权重</span><span>KV 缓存</span><span>训练额外占用</span></div>
        <div id="mem-result" aria-live="polite"></div>
        <label class="mem-option"><input type="checkbox" checked id="rl-offload">训练前将 KV 缓存卸载到主机</label>
        <p>按 GiB 估算。假设权重常驻，生成和训练轮流执行。训练额外占用包含梯度、优化器状态和激活。卸载需要额外传输时间，未计入碎片与运行时开销。</p>
      </div></div>`;
    updateMemory();
  }
  function updateMemory(){
    const [cap,w,kv,t]=[...body.querySelectorAll('[type=range]')].map(el=>{
      el.parentElement.querySelector('output').textContent=el.value+' GiB';return Number(el.value);
    });
    const unload=$('#rl-offload').checked, scale=Math.max(cap,w+kv+t);
    const chart=(label,k,train)=>{
      const total=w+k+train,gap=cap-total;
      return `<div class="mem-case"><strong>${label}</strong><span>${total} / ${cap} GiB</span>
        <div class="mem-bar" style="--cap:${100*cap/scale}%">${[w,k,train].map(v=>`<i style="width:${100*v/scale}%"></i>`).join('')}</div>
        <small class="${gap<0?'over':''}">${gap<0?'超出容量 '+(-gap):'剩余 '+gap} GiB</small></div>`;
    };
    $('#mem-result').innerHTML=chart('生成样本',kv,0)+chart('直接训练',kv,t)+chart(unload?'卸载后训练':'保留缓存训练',unload?0:kv,t);
  }
  let data=[],left='davinci',right='h100',vendor='',query='',pending;
  const item=id=>data.find(d=>d.id===id);
  const normalize=s=>s.toLowerCase().replace(/[\s·.-]/g,'');
  const catalogue=()=>data.filter(d=>(!vendor||d.vendor===vendor)&&normalize([d.vendor,d.name,d.kind,d.year,d.title,d.compute,d.fabric,d.memory,d.takeaway,d.id,d.vendor==='华为'?'华为昇腾 Huawei Ascend':''].join(' ')).includes(normalize(query)));
  function list(){
    const matches=catalogue();
    $('#chip-found').textContent=matches.length+' / '+data.length;
    $('#atlas-jump span').textContent=(query||vendor?matches.length+' / ':'')+data.length+' ↓';
    $('#chip-list').innerHTML=matches.map(c=>`<button data-chip="${c.id}" aria-pressed="${left===c.id}">
      <small>${escape(c.vendor)} · ${c.year}</small><b>${escape(c.name)}</b><span>${escape(c.kind)}</span></button>`).join('')||
      '<div class="no-chips">没有符合条件的架构。<button id="reset-chips">清除筛选</button></div>';
  }
  function detail(j,id){
    const c=item(id);
    const select=`<label class="chip-name"><select data-slot="${j}" aria-label="选择${j?'右':'左'}侧对比架构">${[...new Set(data.map(d=>d.vendor))].map(v=>`<optgroup label="${escape(v)}">${data.filter(d=>d.vendor===v).map(d=>`<option value="${d.id}" ${d.id===id?'selected':''}>${escape(d.name)}</option>`).join('')}</optgroup>`).join('')}</select>${icon('down')}</label>`;
    const demo={davinci:'a2','ascend-910b':'a2',h100:'hopper',mi300x:'mi300','tpu-v4':'tpu',cloudmatrix384:'cloud'}[id];
    return `<div class="chip-intro">
        <div class="chip-meta">${escape(c.vendor)} · ${escape(c.kind)} · ${c.year} ${c.status?`<em>${escape(c.status)}</em>`:''}</div>${select}
        <p>${escape(c.title)}</p>${demo?`<button class="show-demo" data-demo="${demo}">${icon('play')} 观看演示</button>`:''}
      </div>
      ${[['compute','计算单元'],['memory','存储与数据流'],['fabric','互联与扩展'],['takeaway','应用分析']].map(([field,label])=>`<div class="spec-block"><h4>${label}</h4><p>${escape(c[field])}</p></div>`).join('')}
      <div class="spec-block chip-sources"><h4>原始资料</h4>${c.sources.map(s=>external(s.title,s.url)).join('')}</div>`;
  }
  function setPair(a,b,jump=false,update=true){
    if(!data.length){pending=[a,b,jump,update];if(jump)scrollAtlas();return;}
    const first=item(a)?a:left,second=item(b)?b:right;
    if(first===second){
      [left,right]=[right,left];
    }else{left=first;right=second;}
    $('#chip-compare').innerHTML=detail(0,left)+detail(1,right);
    for(const el of atlas.querySelectorAll('[data-chip]'))el.setAttribute('aria-pressed',el.dataset.chip===left);
    $('#share-manual').hidden=true;
    if(update)route('compare/'+left+'/'+right);
    if(jump)scrollAtlas();
  }
  async function share(){
    const btn=$('#share-chips');
    route('compare/'+left+'/'+right);
    try{
      await navigator.clipboard.writeText(location.href);
      btn.textContent='链接已复制';
      setTimeout(()=>btn.innerHTML=icon('link')+' 复制对比链接',2000);
    }catch{
      const input=$('#share-manual');input.hidden=false; input.value=location.href;input.select();
    }
  }
  function filter(term){
    query=term.trim();$('#chip-search').value=term;
    list();
  }
  function drawAtlas(){
    const vendors=[...new Set(data.map(d=>d.vendor))];
    const count=new Set(data.flatMap(d=>d.sources.map(s=>s.url.split('#')[0]))).size;
    $('#atlas-jump').innerHTML=`架构图谱 <span>${data.length} ↓</span>`;
    atlas.innerHTML=`<div class="atlas-header">
        <h2>架构图谱</h2><span>${vendors.length} 家厂商 · ${data.length} 个条目 · ${count} 份资料</span>
        <button id="share-chips">${icon('link')} 复制对比链接</button>
        <input id="share-manual" aria-label="对比链接" readonly hidden>
      </div>
      <div class="atlas-grid">
        <div class="chip-directory">
          <div class="dir-controls">
            <label>${icon('search')}<input type="search" placeholder="搜索架构、型号或技术" aria-label="在架构图谱中搜索" id="chip-search"></label>
            <div><select id="vendor-filter" aria-label="按厂商筛选"><option value="">全部厂商</option>${vendors.map(v=>`<option>${escape(v)}</option>`).join('')}</select><span id="chip-found" aria-live="polite"></span></div>
          </div>
          <div id="chip-list"></div>
        </div>
        <div id="chip-compare"></div>
      </div>
      <p class="atlas-note">选目录可更换第一项，也可以点两侧型号自由组合。年份为产品公开或所引资料的年份。条目依据厂商文档和论文整理，应用分析是基于公开设计的推断。资料截至 2026 年 12 月 23 日。</p>`;
    filter($('#search').value);
    setPair(...(pending||[left,right,false,false]));
    atlas.oninput=e=>{if(e.target.id==='chip-search') {query=e.target.value.trim();list();}};
    atlas.onchange=e=>{
      const el=e.target;
      if(el.id==='vendor-filter'){vendor=el.value;list();}
      if(el.dataset.slot!==undefined){
        const slot=+el.dataset.slot;
        setPair(slot?left:el.value,slot?el.value:right);
        $('#chip-compare [data-slot="'+slot+'"]').focus({preventScroll:true});
      }
    };
    atlas.onclick=e=>{
      const b=e.target.closest('button');if(!b)return;
      if(b.dataset.chip){
        setPair(b.dataset.chip,right);
        if(matchMedia('(max-width:900px)').matches)$('#chip-compare').scrollIntoView({block:'start'});
      }
      if(b.dataset.demo){
        const k=b.dataset.demo;
        render(k==='cloud'?'chip':'core',k);
        route(k);readyTop();$('#arch-play').focus({preventScroll:true});
      }
      if(b.id==='share-chips')share();
      if(b.id==='reset-chips'){vendor='';$('#vendor-filter').value='';filter('');$('#chip-search').focus();}
    };
  }
  async function loadData(){
    try{
      const response=await fetch('data/architectures.json?v=20261223-m44.3');
      if(!response.ok)throw Error(response.status);
      data=(await response.json()).items;
      drawAtlas();
    }catch(err){
      console.warn('Architecture catalogue',err);
      atlas.innerHTML='<p>图谱暂时未能载入。<button class="ghost-btn">重试</button></p>';
      atlas.querySelector('button').onclick=loadData;
    }
  }

  function fromHash(){
    const [tab,key,a,b]=location.hash.slice(1).split('/');
    if(tab!=='arch'||!profiles)return;
    if(body.classList.contains('enlarged'))expand(false);
    if(key==='compare'){
      if(!view)render('core');
      setPair(a,b,true,false);
    }else if(key==='rl')render('rl');
    else if(Object.hasOwn(profiles,key)){
      const n=Number(a);
      const valid=n>=1 && n<=profiles[key].steps.length && Number.isInteger(n);
      if(valid)playing=false;
      render(key==='cloud'?'chip':'core',key,valid?n-1:0);
    }else if(!view)render('core');
  }
  async function mount(){
    if(started||app.hidden)return;
    started=true;
    loadData();
    try{
      [diagrams,{profiles}]=await Promise.all([import('./chip-diagram.mjs?v=20261223-m44.3'),import('./chip-paths.mjs?v=20261223-m44.3')]);
      fromHash();
      if(!view)render('core');
      app.addEventListener('click',handleAction);
      body.addEventListener('keydown',handleKey);
      body.addEventListener('change',changeControl);
      body.addEventListener('input',()=>{if(view==='rl')updateMemory();});
      window.addEventListener('hashchange',fromHash);
      document.addEventListener('visibilitychange',syncPlayer);
      reduced.addEventListener('change',()=>{if(reduced.matches){playing=false;syncPlayer();}});
      new IntersectionObserver(([entry])=>{inView=entry.isIntersecting;syncPlayer();}).observe(body);
      const search=$('#search');
      search.addEventListener('input',()=>{if($('#chip-search'))filter(search.value);});
      search.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('#chip-search'))filter('');});
      search.addEventListener('keydown',e=>{if(e.key==='Enter'&&!app.hidden){scrollAtlas();search.blur();}});
    }catch(err){
      console.warn('Architecture player',err);
      body.innerHTML='<div class="empty">未能载入演示。<button class="ghost-btn">重试</button></div>';
      body.querySelector('button').onclick=()=>location.reload();
    }
  }
  window.wireArch=()=>{
    if(app.dataset.wired)return;
    app.dataset.wired='1';
    new MutationObserver(()=>{
      if(app.hidden && body.classList.contains('enlarged'))expand(false);
      mount();if(view)syncPlayer();
    }).observe(app,{attributes:true,attributeFilter:['hidden']});
    mount();
  };
})();
