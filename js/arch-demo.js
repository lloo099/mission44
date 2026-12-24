/* Independent of the dashboard feeds. Load the diagrams and catalogue only on the architecture tab. */
(() => {
  const $=s=>document.querySelector(s);
  const app=$('#arch'),body=$('#arch-body'),atlas=$('#chip-atlas');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const icons={
    orbit:'<ellipse cx="12" cy="12" rx="10" ry="4" transform="rotate(-26 12 12)"/><circle cx="12" cy="12" r="7.5"/>',
    chip:'<rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3M9 9h6v6H9z"/>',
    split:'<path d="m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    labels:'<path d="M3 6V4h18v2M12 4v16M8 20h8"/>',
    reset:'<path d="M3 5v6h6M4 10a8.5 8.5 0 1 1 1 7"/>',
    rotate:'<path d="M7 5c2-1 4-1 5-1 5.6 0 10 3 10 7s-4.4 7-10 7S2 15 2 11M8 14l4 4-4 4"/>',
    top:'<path d="M4 4h16v16H4zM4 12h16M12 4v16"/>',
    in:'<path d="M4 12h16M12 4v16"/>',outward:'<path d="M4 12h16"/>',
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
  let diagrams,profiles,aliases,view,selected='davinci',lastCore='davinci',index=0,playing=!reduced.matches;
  let speed=1,elapsed=0,frame,last=0,inView=false,started=false;
  const current=()=>profiles[selected];
  const steps=()=>current().steps;
  const scrollAtlas=()=>atlas.scrollIntoView({block:'start',behavior:reduced.matches?'instant':'smooth'});
  const sourceButton=(label,id)=>`<button class="to-record" data-record="${id}">${label} ↓</button>`;
  function syncPlayer(){
    cancelAnimationFrame(frame);last=0;
    const run=playing && view!=='rl' && !app.hidden && inView && !document.hidden && !app.querySelector("dialog[open]");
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
    if(!reduced.matches)model?.animate(elapsed);
    frame=requestAnimationFrame(tick);
  }
  // A small exact dot product connects the data path to a numerical result.
  let cell=1;
  function showProduct(){
    const root=$('#dot-product');
    if(!root)return;
    const a=[1,2,-1,3],b=[2,1,1,-2],x=cell%2,y=Math.floor(cell/2);
    const product=a.map((_,i)=>a[i-i%2]*b[i%2]+a[i-i%2+1]*b[i%2+2]);
    const activated=(selected==='davinci'||selected==='atlas')&&index>=5;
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
    selectedPart=-1;
    model.highlight(s.parts);
    for(const el of body.querySelectorAll('[data-step]')){
      el.setAttribute('aria-current',+el.dataset.step===index?'step':'false');
      el.classList.toggle('done',+el.dataset.step<index);
    }
    $('#arch-narr').innerHTML=`<div class="step-no">STEP ${pad(index+1)} <span>/ ${pad(steps().length)}</span></div>
      <h3>${escape(s.title)}</h3><div class="data-route">${escape(s.route)}</div><p>${escape(s.body)}</p>`;
    showProduct();
    if(manual){playing=false;syncPlayer();route(selected+'/'+(index+1));}
  }
  function choosePart(slot){
    const p=current(),part=p.parts.get(slot);
    if(!part)return;
    if(selectedPart===slot){showStep(index,true);return;}
    selectedPart=slot;playing=false;syncPlayer();
    const related=p.steps.flatMap((s,i)=>s.parts.includes(slot)?[i]:[]);
    model.highlight([slot],slot);
    $('#arch-narr').innerHTML=`<div class="step-no">${escape(p.scope)} · 部件说明</div>
      <h3>${escape(part.name)}</h3><p>${escape(part.info)}</p>
      <div class="part-steps">${related.map(i=>`<button data-step="${i}">${pad(i+1)} ${escape(p.steps[i].label)}</button>`).join('')}</div>
      <button id="return-step">← 返回第 ${index+1} 步</button>`;
    if(matchMedia('(max-width:680px)').matches){
      const bottom=$('#arch-narr').getBoundingClientRect().bottom;
      if(bottom>innerHeight-15){
        const parent=body.classList.contains('enlarged')?body:window;
        parent.scrollBy({top:Math.min(bottom-innerHeight+24,Math.max(0,$('.die-frame').getBoundingClientRect().top-112)),behavior:reduced.matches?'instant':'smooth'});
      }
    }
  }
  const cameraButton=(id,label)=>`<button class="cam-btn" data-cam="${id}" title="${label}" aria-label="${label}">${icon(id)}</button>`;
  function updateCamera(o,labels){
    $('#zoom-state').textContent=Math.round(o.zoom*100)+'%';
    const split=$('[data-cam="split"]');
    split.setAttribute('aria-pressed',o.explode>=.5);
    split.querySelector('span').textContent=o.explode>=.5?'合拢':'分层';
    $('[data-cam="labels"]').setAttribute('aria-pressed',labels);
    $('[data-cam="in"]').disabled=o.zoom>=2.4;
    $('[data-cam="outward"]').disabled=o.zoom<=.65;
  }
  let model,selectedPart=-1,lastSystem='cloudmatrix384';
  const modeFor=k=>['cloudmatrix384','atlas-960'].includes(k)?'chip':'core';
  function render(mode,which,n=0){
    model?.destroy();model=null;
    view=mode;
    for(const b of app.querySelectorAll('[data-view]'))b.setAttribute('aria-pressed',b.dataset.view===view);
    if(view==='rl'){syncPlayer();renderMemory();return;}
    selected=which||(view==='chip'?lastSystem:lastCore);
    if(view==='core')lastCore=selected;else lastSystem=selected;
    const p=current(),enlarged=body.classList.contains('enlarged');
    const name=p.chip==='davinci'?'昇腾 Da Vinci · '+(selected==='atlas'?'耦合':'A2 分离'):p.vendor+' '+p.name;
    body.innerHTML=`<div class="sim-main">
      <div class="sim-visual">
        <div class="visual-tools">
          <button id="choose-chip" aria-haspopup="dialog" title="切换芯片架构">${icon('chip')}<span>${escape(name)}</span>${icon('down')}</button>
          <div class="sim-tool-group">${cameraButton('labels','显示或隐藏部件名称')}
            <button class="cam-btn" data-cam="split" aria-label="切换分层视图" title="分开或合拢部件">${icon('split')}<span>分层</span></button>
            <button id="expand-chip" class="cam-btn" aria-label="${enlarged?'退出放大':'放大演示'}" title="${enlarged?'退出放大':'放大演示'}">${icon(enlarged?'close':'full')}</button>
          </div>
        </div>
        <div class="die-frame">
          <canvas class="model-3d" tabindex="0" aria-label="${escape(name)} 三维模型。方向键旋转，按加减键缩放，Home 键复位，Tab 键选择部件。"></canvas>
          <canvas class="packets" aria-hidden="true"></canvas>
        </div>
        <div class="sim-caption">
          <span class="gesture">${icon('orbit')}<span>拖动旋转<span class="long-tip"> · 点击部件</span></span></span>
          <div class="cam-tools">${cameraButton('rotate','旋转 45°')}${cameraButton('top','切换俯视角度')}<i></i>${cameraButton('outward','缩小模型')}<span id="zoom-state">100%</span>${cameraButton('in','放大模型')}<i></i>${cameraButton('reset','复位视角')}</div>
        </div>
      </div>
      <div class="sim-side">
        <div class="scene-summary"><span>${escape(p.scope)}级示意${p.status?' · '+escape(p.status):''}</span>${escape(p.focus)}</div>
        <div id="arch-narr" aria-live="off"></div>
        ${p.math?`<details class="dot-box"><summary>矩阵算例 · 选择输出格</summary><div id="dot-product"></div></details>`:''}
        <div class="sim-links">${sourceButton('架构解析',p.chip)}${external('原始资料',p.url)}
          ${p.chip==='davinci'?`<button data-switch="${selected==='atlas'?'davinci':'atlas'}">切到${selected==='atlas'?'分离':'耦合'}架构</button>`:''}
        </div>
      </div>
    </div>
    <div class="sim-controls">
      <div class="sim-transport">
        <button id="arch-prev" aria-label="上一步" title="上一步">${icon('prev')}</button>
        <button id="arch-play"></button>
        <button id="arch-next" aria-label="下一步" title="下一步">${icon('next')}</button>
      </div>
      <div class="sim-track" aria-label="切换步骤">${steps().map((s,i)=>`<button data-step="${i}" aria-label="第 ${i+1} 步，${escape(s.title)}"><i></i><span>${escape(s.label)}</span></button>`).join('')}</div>
      <label class="sim-rate"><select id="arch-speed" aria-label="播放速度">${[.5,.75,1,1.25,1.5,2].map(v=>`<option value="${v}" ${speed===v?'selected':''}>${v}×</option>`).join('')}</select>${icon('down')}</label>
    </div>`;
    model=diagrams.mountModel($('.die-frame'),p,choosePart,updateCamera);
    showStep(n);
    syncPlayer();
  }
  function switchChip(key){
    if(!Object.hasOwn(profiles,key))return;
    const preserve=profiles[key].chip==='davinci'&&current()?.chip==='davinci'&&view!=='rl';
    render(modeFor(key),key,preserve?index:0);
    route(key+(playing?'':'/'+(index+1)));
    $('#choose-chip').focus({preventScroll:true});
  }
  function openPicker(){
    const dialog=document.createElement('dialog');
    dialog.className='model-picker';dialog.setAttribute('aria-labelledby','picker-title');
    dialog.innerHTML=`<div class="picker-heading"><h3 id="picker-title">选择 3D 架构</h3><button aria-label="关闭选择器" id="close-picker">${icon('close')}</button></div>
      <div class="picker-input"><label>${icon('search')}<input type="search" placeholder="型号、厂商或部件" id="find-model" autocomplete="off" autofocus aria-label="搜索架构"></label>
      <select aria-label="选择厂商" id="filter-model"><option value="">全部厂商</option>${[...new Set(data.map(d=>d.vendor))].map(v=>`<option>${escape(v)}</option>`).join('')}</select></div>
      <div class="picker-note" aria-live="polite"></div><div class="picker-list"></div>`;
    app.appendChild(dialog);
    const field=$('#find-model'),filter=$('#filter-model'),list=dialog.querySelector('.picker-list');
    function results(){
      const matches=matchingChips(field.value,filter.value,false);
      dialog.querySelector('.picker-note').textContent=matches.length+' / '+data.length+' 个架构 · 布局和流速仅作示意';
      list.innerHTML=matches.map(c=>{
        const p=profiles[c.id];
        return `<button data-pick="${c.id}" aria-pressed="${c.id===current().chip}"><span>${escape(c.vendor)} · ${escape(p.scope)}</span><strong>${escape(c.name)}</strong><small>${escape(p.focus)}</small></button>`;
      }).join('')||'<p class="no-chips">没有找到匹配项，试试其他型号或厂商。</p>';
      list.scrollTop=0;
    }
    field.oninput=filter.onchange=results;
    field.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)list.querySelector('button')?.click();};
    dialog.onclick=e=>{
      if(e.target===dialog||e.target.closest('#close-picker')){dialog.close();return;}
      const key=e.target.closest('[data-pick]')?.dataset.pick;
      if(key){dialog.close();switchChip(key);}
    };
    dialog.onclose=()=>{dialog.remove();syncPlayer();};
    results();dialog.showModal();syncPlayer();
    list.querySelector('[aria-pressed=true]')?.scrollIntoView({block:'nearest'});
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
    if(part){choosePart(+part.dataset.part);return;}
    const b=e.target.closest('button');if(!b)return;
    if(b.dataset.cam){model?.setCamera(b.dataset.cam==='outward'?'out':b.dataset.cam);return;}
    if(b.dataset.switch){switchChip(b.dataset.switch);return;}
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
      case 'choose-chip':openPicker();break;
      case 'return-step':showStep(index,true);break;
      case 'arch-play':if(selectedPart!==-1)showStep(index);playing=!playing;syncPlayer();route(selected+(playing?'':'/'+(index+1)));break;
      case 'arch-next':showStep(index+1,true);break;
      case 'arch-prev':showStep(index-1,true);break;
      case 'expand-chip':expand(!body.classList.contains('enlarged'));break;
      case 'atlas-jump':scrollAtlas();break;
      case 'mem-reset':renderMemory();break;
    }
  }
  function handleKey(e){
    if(e.key==='Escape' && body.classList.contains('enlarged'))expand(false);
    if((e.key==='ArrowRight'||e.key==='ArrowLeft') && view!=='rl' && !e.target.closest('select')){
      e.preventDefault();showStep(index+(e.key==='ArrowRight'?1:-1),true);
    }
  }
  function changeControl(e){
    if(e.target.id==='arch-speed'){
      speed=Number(e.target.value);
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
  const normalize=s=>s.normalize("NFKC").toLowerCase()
    .replace(/昇腾|升腾/g,'ascend').replace(/华为/g,'huawei').replace(/英伟达|英偉達/g,'nvidia')
    .replace(/谷歌/g,'google').replace(/微软/g,'microsoft').replace(/英特尔/g,'intel')
    .replace(/高通/g,'qualcomm').replace(/苹果/g,'apple').replace(/亚马逊/g,'aws')
    .replace(/[\s·._-]/g,'');
  function matchingChips(term,brand,full){
    const tokens=term.trim().split(/\s+/).map(normalize);
    return data.filter(d=>{
      if(brand && d.vendor!==brand)return false;
      if(!term.trim())return true;
      const p=profiles[d.id],short=d.id.replace(/^ascend-/,'');
      const names=[d.name,d.id,d.vendor,d.vendor+short,d.vendor+d.name,d.kind,p.focus,
        ...Array.from(p.parts.values(),x=>x.name)];
      if(d.vendor==='华为')names.push('ascend'+short,'atlas'+short);
      if(full)names.push(d.year,d.title,d.compute,d.fabric,d.memory,d.takeaway);
      const index=normalize(names.join('|'));
      return tokens.every(token=>index.includes(token));
    });
  }
  function list(){
    const matches=matchingChips(query,vendor,true);
    $('#chip-found').textContent=matches.length+' / '+data.length;
    $('#atlas-jump span').textContent=(query||vendor?matches.length+' / ':'')+data.length+' ↓';
    $('#chip-list').innerHTML=matches.map(c=>`<button data-chip="${c.id}" aria-pressed="${left===c.id}">
      <small>${escape(c.vendor)} · ${c.year}</small><b>${escape(c.name)}</b><span>${escape(c.kind)}</span></button>`).join('')||
      '<div class="no-chips">没有符合条件的架构。<button id="reset-chips">清除筛选</button></div>';
  }
  function detail(j,id){
    const c=item(id);
    const select=`<label class="chip-name"><select data-slot="${j}" aria-label="选择${j?'右':'左'}侧对比架构">${[...new Set(data.map(d=>d.vendor))].map(v=>`<optgroup label="${escape(v)}">${data.filter(d=>d.vendor===v).map(d=>`<option value="${d.id}" ${d.id===id?'selected':''}>${escape(d.name)}</option>`).join('')}</optgroup>`).join('')}</select>${icon('down')}</label>`;
    return `<div class="chip-intro">
        <div class="chip-meta">${escape(c.vendor)} · ${escape(c.kind)} · ${c.year} ${c.status?`<em>${escape(c.status)}</em>`:''}</div>${select}
        <p>${escape(c.title)}</p><button class="show-demo" data-demo="${id}">${icon("chip")} 3D 架构演示</button>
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
      <p class="atlas-note">选目录可更换第一项，也可以点两侧型号自由组合。年份为产品公开或所引资料的年份。条目依据厂商文档和论文整理，应用分析是基于公开设计的推断。3D 模型按数据流组织，部件数量、物理位置和播放速度仅作示意。资料截至 2026 年 12 月 24 日。</p>`;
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
        switchChip(k);readyTop();
      }
      if(b.id==='share-chips')share();
      if(b.id==='reset-chips'){vendor='';$('#vendor-filter').value='';filter('');$('#chip-search').focus();}
    };
  }
  function fromHash(){
    const [tab,raw,a,b]=location.hash.slice(1).split('/');
    const key=Object.hasOwn(aliases,raw)?aliases[raw]:raw;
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
      render(modeFor(key),key,valid?n-1:0);
      readyTop();
    }else if(!view)render('core');
  }
  async function mount(){
    if(started||app.hidden)return;
    started=true;
    try{
      const [renderer,pathModule,response]=await Promise.all([
        import('./chip-diagram.mjs?v=3d.1'),import('./chip-paths.mjs?v=3d.1'),
        fetch('data/architectures.json?v=3d.1')
      ]);
      if(!response.ok)throw Error(response.status);
      data=(await response.json()).items;
      diagrams=renderer;aliases=pathModule.aliases;profiles=pathModule.buildProfiles(data);
      drawAtlas();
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
