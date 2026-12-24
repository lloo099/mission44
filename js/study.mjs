import {tracks, lessons, terms} from './study-data.mjs';
import {setting, progress, onProgress} from './study-progress.mjs';
import {mountPractice} from './study-labs.mjs';

const paths={
  grid:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  list:'M4 5h1m4 0h11M4 12h1m4 0h11M4 19h1m4 0h11',
  book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  check:'m4 12 5 5 11-11',next:'M4 12h16m-6-6 6 6-6 6',back:'M20 12H4l6-6m-6 6 6 6',
  arrow:'M6 18 18 6M7 6h11v11',down:'m6 9 6 6 6-6',
  panel:'M3 4h18v16H3zM9 4v16',close:'M6 6l12 12M6 18 18 6',
  compass:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M16 8l-2.5 5.5L8 16l2.5-5.5z',
  flask:'M8 3h8m-6 0v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3M7 14h10',
  find:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6'
};
const icon=name=>`<svg class="glyph glyph-${name}" viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
const $=s=>document.querySelector(s);
const pad=n=>String(n).padStart(2,'0');
const units=i=>lessons.filter(l=>l.chapter===i);
const href=l=>'#lesson/'+l.id;

// A sampled surface for the cover. Rows are drawn from back to front so peaks occlude the grid.
function surface(canvas){
  const c=canvas.getContext('2d');
  c.scale(2,2);
  let seed=717;
  const rand=()=>((seed=seed*16807%2147483647)/2147483647);
  for(let i=0;i<520;i++){
    c.fillStyle='rgba(203,227,255,'+(.12+rand()*.6)+')';
    c.fillRect(rand()*640,rand()*320,rand()*1.5,1);
  }
  function height(x,z){
    const bump=(a,b,r)=>Math.exp(-((x-a)**2+(z-b)**2)/r);
    return 5+157*bump(.4,-.12,.15)+58*bump(-.41,.14,.10)+53*bump(.98,.45,.14)+
      22*bump(-.12,-.58,.18)+5*Math.sin(11*x+3*z)*Math.cos(7*z)+2*Math.sin(24*x+12*z);
  }
  function vertex(i,j){
    const x=i/34,z=j/32,h=height(x,z);
    return [304+148*x-95*z,207+24*x+76*z-h,h];
  }
  function color(h,a){
    const t=Math.min(1,h/135),k=t*t;
    return 'rgba('+Math.round(64+191*Math.min(1,t*1.7))+','+Math.round(151+88*t-104*k)+','+Math.round(222-170*t)+','+a+')';
  }
  for(let j=-33;j<=42;j++){
    const row=[];
    for(let i=-70;i<=73;i++)row.push(vertex(i,j));
    c.beginPath();for(const [x,y] of row)c.lineTo(x,y);
    c.lineTo(800,460);c.lineTo(-100,460);c.fillStyle='#0b1523';c.fill();
    for(let k=1;k<row.length;k++){
      const [x,y,h]=row[k],p=row[k-1],q=vertex(k-70,j+1);
      c.beginPath();c.moveTo(p[0],p[1]);c.lineTo(x,y);c.lineTo(q[0],q[1]);
      c.lineWidth=j%4===0?1.1:.7;c.strokeStyle=color(h,.38+Math.min(.58,h/135));c.stroke();
    }
  }
  for(const [i,j] of [[13,-4],[-14,4],[35,16]]){
    const [x,y]=vertex(i,j);
    c.strokeStyle='#ffd29992';c.lineWidth=.7;c.setLineDash([2,3]);c.beginPath();c.moveTo(x,y);c.lineTo(x,y-42);c.stroke();c.setLineDash([]);
    c.beginPath();c.arc(x,y,4,0,Math.PI*2);c.fillStyle='#fff1ce';c.shadowColor='#ff8e30';c.shadowBlur=18;c.fill();c.shadowBlur=0;
    c.beginPath();c.arc(x,y,9,0,Math.PI*2);c.stroke();
  }
}

export function mountStudy(bookmark){
  const side=$('#trail'), view=$('#study-view'), drawer=$('#mobile-trail');
  const mobile=matchMedia('(max-width:1000px)');
  const opened=new Set([0]);
  let mode=setting('view')==='list'?'list':'grid';
  let compact=setting('compact')==='yes',active=null,section='';
  function syncTrail(){
    const {count,total,done,persistent}=progress();
    const entry=(l)=>`<a href="${href(l)}" ${l===active?'aria-current="page"':''}><span>${l.number}</span>${l.title}${done.has(l.id)?icon('check'):''}</a>`;
    const nav=`<div class="trail-top"><a href="#map" ${section==='map'?'aria-current="page"':''}>${icon('compass')}课程总览</a>
        <button data-collapse title="收起目录" aria-label="收起目录">${icon(mobile.matches?'close':'panel')}</button>
        <a href="#terms" ${section==='terms'?'aria-current="page"':''}>${icon('book')}术语索引</a></div>
      <div class="trail-head">课程目录<button data-all>${opened.size?'全部收起':'全部展开'}</button></div>
      <nav class="outline" aria-label="按主题浏览">${tracks.map((track,i)=>{
        const group=units(i);
        return `<div class="topic ${active?.chapter===i?'current':''}">
          <button data-chapter="${i}" aria-expanded="${opened.has(i)}"><span>${pad(i+1)}</span>${track.title}
            ${group.every(l=>done.has(l.id))?icon('check'):icon('down')}</button>
          <div ${opened.has(i)?'':'hidden'}>${group.map(entry).join('')}</div>
        </div>`;
      }).join('')}</nav>
      <div class="trail-foot"><div>已完成 <b>${count} / ${total} 节</b></div>
      <progress aria-label="学习进度" value="${count}" max="${total}"></progress>
      <small>${persistent?'进度仅保存在此浏览器':'当前窗口无法长期保存进度'}</small></div>`;
    const pane=mobile.matches?drawer:side;
    const scroll=pane.querySelector('.outline')?.scrollTop||0;
    (mobile.matches?side:drawer).replaceChildren();
    pane.innerHTML=nav;
    pane.querySelector('.outline').scrollTop=scroll;
    $('.campus').classList.toggle('compact',compact&&!mobile.matches);
    $('#open-trail').setAttribute('aria-controls',pane.id);
    $('#open-trail').innerHTML=icon('panel')+'课程目录';
    $('#compact-progress').textContent=count+' / '+total+' 节';
  }
  function toggle(e){
    const el=e.target.closest('button,a');
    if(!el)return;
    if(el.tagName==='A'){if(drawer.open)drawer.close();return;}
    if(el.hasAttribute('data-collapse')){
      if(drawer.open)drawer.close();
      else{compact=true;setting('compact','yes');syncTrail();$('#open-trail').focus({preventScroll:true});}
      return;
    }
    const num=el.dataset.chapter;
    if(num!==undefined)opened.has(+num)?opened.delete(+num):opened.add(+num);
    else if(opened.size)opened.clear();
    else tracks.forEach((_,i)=>opened.add(i));
    syncTrail();
    $(num!==undefined?'[data-chapter="'+num+'"]':'[data-all]').focus({preventScroll:true});
  }
  side.onclick=toggle;
  drawer.onclick=e=>{if(e.target===drawer)drawer.close();else toggle(e);};
  $('#open-trail').onclick=()=>{
    if(mobile.matches)drawer.showModal();
    else{compact=false;setting('compact','no');syncTrail();$('[data-collapse]').focus({preventScroll:true});}
  };
  mobile.addEventListener('change',()=>{if(drawer.open)drawer.close();syncTrail();});

  function cards(){
    const {done}=progress();
    const cards=$('#topics');
    cards.className=mode;
    view.querySelectorAll('[data-layout]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.layout===mode));
    cards.innerHTML=tracks.map((track,i)=>{
      const group=units(i),first=group.find(l=>!done.has(l.id))||group[0];
      const complete=group.filter(l=>done.has(l.id)).length;
      return `<article class="track-card" id="topic-${track.id}">
        <a class="cover-link" href="${href(first)}">
          <div class="track-art"><img src="assets/frontier/${track.art}-sm.webp" alt="" width="920" height="460"><span>${pad(i+1)}</span></div>
          <div class="track-intro"><h3>${track.title}<small>${complete} / ${group.length}</small></h3>
            <p>${track.intro}</p></div>
        </a>
        <div class="track-links">${group.map(l=>`<a href="${href(l)}" class="${done.has(l.id)?'complete':''}">
          <span>${l.number}</span>${l.title}${done.has(l.id)?icon('check'):icon('next')}</a>`).join('')}</div>
      </article>`;
    }).join('');
  }
  function overview(){
    document.title='学习地图 · mission717';
    const {count,total,next,action,last}=progress();
    view.innerHTML=`<section class="map-banner">
      <canvas id="mesh" width="1280" height="640" aria-hidden="true"></canvas>
      <div class="banner-copy">
        <div class="eyebrow">MISSION717　/　学习地图</div>
        <h1>从实验读懂前沿科学</h1>
        <p class="figures"><span>${icon('grid')}${tracks.length} 个主题</span><span>${icon('flask')}${total} 节短课</span><span>${icon('book')}${terms.length} 个术语</span></p>
        <div class="map-actions"><a class="primary" href="${href(next)}">${action}${icon('next')}</a>
          <a class="secondary" href="#terms">${icon('book')}查术语</a></div>
        ${last?`<p class="resume">${count===total?'全部完成 · 复习':'接下来'}　${next.number}　${next.title}</p>`:''}
      </div></section>
      <div class="tracks-heading"><h2>主题课程</h2>
        <div class="view-toggle" role="group" aria-label="选择课程视图"><button data-layout="grid" title="卡片视图" aria-label="卡片视图">${icon('grid')}</button><button data-layout="list" aria-label="目录视图" title="目录视图">${icon('list')}</button></div>
      </div>
      <div id="topics"></div>`;
    surface($('#mesh'));
    cards();
    view.querySelectorAll('[data-layout]').forEach(btn=>btn.onclick=()=>{
      mode=btn.dataset.layout;setting('view',mode);cards();
    });
  }
  function glossary(term){
    document.title=(term?term.name:'术语索引')+' · 学习地图 · mission717';
    view.innerHTML=`<section class="glossary">
      <a class="crumb" href="#map">${icon('back')}学习地图</a>
      <h1>术语索引</h1>
      <div class="term-search"><label>${icon('find')}<input type="search" placeholder="按中英文名称或释义查找" aria-label="搜索术语"></label>
      <select aria-label="按主题筛选"><option value="">全部主题</option>${tracks.map((t,i)=>`<option value="${i}">${t.title}</option>`).join('')}</select></div>
      <div class="term-count" role="status"></div>
      <div id="definitions"></div>
    </section>`;
    const input=view.querySelector('input'),filter=view.querySelector('select');
    function results(){
      const q=input.value.toLowerCase().trim();
      const found=terms.filter(t=>(!filter.value||+filter.value===t.unit.chapter)&&
        [t.name,t.en,t.meaning].join(' ').toLowerCase().includes(q));
      if(term&&found.includes(term))found.unshift(...found.splice(found.indexOf(term),1));
      $('.term-count').textContent=found.length+' / '+terms.length+' 个术语';
      $('#definitions').innerHTML=found.map(t=>`<article class="definition ${t===term?'highlight':''}">
        <div><h2>${t.name}</h2>${bookmark({id:'term-'+t.id,title:t.name})}</div>
        <small lang="en">${t.en}</small><p>${t.meaning}</p>
        <a href="${href(t.unit)}">${t.unit.number}　${t.unit.title}${icon('next')}</a></article>`).join('')||
        '<p>没有匹配的术语。<button id="clear-terms">清除筛选</button></p>';
      if($('#clear-terms'))$('#clear-terms').onclick=()=>{filter.value=input.value='';results();input.focus();};
    }
    input.oninput=filter.onchange=results;
    results();
  }
  function lesson(unit){
    const idx=lessons.indexOf(unit),track=tracks[unit.chapter];
    const before=lessons[idx-1],after=lessons[idx+1];
    const [question,options,answer,reason]=unit.quiz;
    setting('recent',unit.id);
    document.title=unit.title+' · 学习地图 · mission717';
    view.innerHTML=`<article class="unit">
      <div class="unit-head"><a href="#map" class="crumb">${icon('back')}学习地图</a><span>/</span>${track.title}
        ${bookmark({id:'lesson-'+unit.id,title:unit.title})}</div>
      <div class="eyebrow">第 ${unit.number} 节</div>
      <h1>${unit.title}</h1>
      <p class="prose">${unit.body}</p>
      <div class="unit-terms">${terms.filter(t=>t.unit===unit).map(t=>`<details><summary>${t.name}${icon('down')}</summary>
       <div>${t.meaning} <a href="#terms/${t.id}">${t.en} ${icon('arrow')}</a></div></details>`).join('')}</div>
      <section class="practice">
        <div class="practice-top"><h2>${icon('flask')}动手试试</h2>
        <a href="${unit.link}">${track.resource}${icon('arrow')}</a></div>
        <p>${unit.try}</p>
        <form class="workshop" aria-label="${track.title}交互实验"></form>
      </section>
      <section class="quiz">
        <div class="quiz-top"><h2>检验你的判断</h2><small id="quiz-state"></small></div>
        <p>${question}</p>
        <div class="answers">${options.map((option,i)=>`<button data-answer="${i}" aria-pressed="false"><span>${'ABC'[i]}</span>${option}</button>`).join('')}</div>
        <div class="feedback" role="status"></div>
      </section>
      <nav class="paginate" aria-label="短课翻页">
        <a href="${before?href(before):'#map'}">${icon('back')}${before?'上一节':'总览'}</a>
        <a href="${after?href(after):'#map'}" class="primary">${after?'下一节　'+after.title:'回到学习地图'} ${icon('next')}</a>
      </nav>
    </article>`;
    mountPractice($('.workshop'),track.id,unit.index);
    function quizStatus(){
      const {done}=progress();
      $('#quiz-state').textContent=done.has(unit.id)?'已完成':'答对后记录进度';
      for(const link of view.querySelectorAll('[data-answer]'))link.classList.remove('right','wrong');
    }
    quizStatus();
    $('.answers').onclick=e=>{
      const btn=e.target.closest('[data-answer]');
      if(!btn)return;
      const ok=Number(btn.dataset.answer)===answer;
      if(ok){setting('done.'+unit.id,'1');syncTrail();}
      quizStatus();
      view.querySelectorAll('[data-answer]').forEach(b=>b.setAttribute('aria-pressed',b===btn));
      btn.classList.add(ok?'right':'wrong');
      const output=$('.feedback');
      output.className='feedback '+(ok?'right':'wrong');
      output.textContent=ok?'答对了。'+reason:'再试一次。'+unit.hint;
    };
  }
  function route(initial=false){
    const [part,id]=location.hash.slice(1).split('/');
    active=part==='lesson'?lessons.find(l=>l.id===id):null;
    section=active?'lesson':part==='terms'?'terms':'map';
    if(active){
      opened.add(active.chapter);
      lesson(active);
    }else if(section==='terms')glossary(terms.find(t=>t.id===id));
    else overview();
    syncTrail();
    if(!initial)view.focus({preventScroll:true});
    window.scrollTo({top:0,behavior:'instant'});
  }
  addEventListener('hashchange',()=>route());
  onProgress(()=>{
    syncTrail();
    if(section==='map')overview();
    if(active)$('#quiz-state').textContent=progress().done.has(active.id)?'已完成':'答对后记录进度';
  });
  route(true);
}
