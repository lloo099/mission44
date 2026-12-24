import {timing} from './dispatch-51.mjs';
const fmt=n=>n.toLocaleString('en-US');
const signed=n=>n<0?'('+n+')':n;
const words=(title,text)=>`<div class="meter"><b>${title}</b><span>${text}</span></div>`;
const range=(name,title,min,max,value,step=1)=>`<label class="range-label">${title}<output data-value="${name}"></output>
  <input type="range" name="${name}" min="${min}" max="${max}" value="${value}" step="${step}"></label>`;
const choices=(name,title,options,value)=>`<fieldset><legend>${title}</legend><div class="choice-row">
  ${options.map(([k,v])=>`<label><input type="radio" name="${name}" value="${k}" ${k===value?'checked':''}><span>${v}</span></label>`).join('')}
  </div></fieldset>`;
const toggle=(name,label,on=false)=>`<label class="tick"><input name="${name}" type="checkbox" ${on?'checked':''}>${label}</label>`;

export function multiply(first,cell,relu){
  const a=[first,2,-1,3], b=[2,1,1,-2];
  const dot=i=>a[i-i%2]*b[i%2]+a[i-i%2+1]*b[i%2+2];
  const raw=a.map((_,i)=>dot(i)), result=raw.map(n=>relu?Math.max(n,0):n);
  const i=cell-cell%2,j=cell%2;
  return {a,b,raw,result,i,j};
}

function chip(i){
  return {
    form:range('first','左矩阵首项',-3,4,1)+toggle('relu','应用 ReLU',i===2),
    draw({stage,field,output}){
      const first=Number(field('first').value),relu=field('relu').checked;
      const cell=Number(field('cell')?.value??1);
      const {a,b,result,raw,i,j}=multiply(first,cell,relu);
      output('first',first);
      function grid(list,select,interactive=false){
        return `<div class="mat-grid">${list.map((n,k)=>interactive?
          `<label><input type="radio" name="cell" value="${k}" ${k===cell?'checked':''} aria-label="第 ${1+Math.floor(k/2)} 行第 ${1+k%2} 列，${n}"><span>${n}</span></label>`:
          `<span class="${select(k)?'picked':''}">${n}</span>`).join('')}</div>`;
      }
      const old=stage.contains(document.activeElement);
      stage.innerHTML=`<div class="matrices">${grid(a,k=>k===i||k===i+1)} × ${grid(b,k=>k%2===j)} ${relu?'→':'='} ${grid(result,null,true)}</div>
        <div class="equation">${a[i]} × ${signed(b[j])} + ${signed(a[i+1])} × ${signed(b[j+2])} = ${raw[cell]}</div>
        <p>${relu?'ReLU('+raw[cell]+') = '+result[cell]:'输出位于第 '+(i/2+1)+' 行、第 '+(j+1)+' 列'}</p>`;
      if(old)stage.querySelector(':checked').focus({preventScroll:true});
    }
  };
}

// Preserve the ring model and normalization used by the main imaging experiment.
function ring(canvas,frame){
  const c=canvas.getContext('2d'),img=c.createImageData(canvas.width,canvas.height);
  let max=0; for(const val of frame)max=Math.max(max,val);
  const stops=[[3,5,9],[79,13,15],[202,46,8],[250,125,15],[255,190,60],[255,251,214]];
  frame.forEach((val,i)=>{
    const x=Math.pow(Math.max(0,val)/max,.9)*5,j=Math.min(Math.floor(x),4);
    for(let k=0;k<3;k++)img.data[i*4+k]=stops[j][k]+(stops[j+1][k]-stops[j][k])*(x-j);
    img.data[i*4+3]=255;
  });
  c.putImageData(img,0,0);
}
function sky(i){
  const size=180;
  const figure=label=>`<figure><canvas width="${size}" height="${size}" aria-label="${label}"></canvas><figcaption>${label}</figcaption></figure>`;
  return {
    form:range('km','最长投影基线',2000,12500,i?12000:6000,100)
      +choices('directions','采样方向',[[3,'3 个'],[8,'8 个'],[24,'24 个']],i?3:24),
    draw({stage,field,output}){
      const km=Number(field('km').value),n=Number(field('directions').value);
      if(!stage.children.length){
        stage.innerHTML=`<div class="twins">${figure('合成原图')}${figure('重建结果')}</div><p></p>`;
        ring(stage.querySelector('canvas'),experiments.sky(size));
      }
      ring(stage.querySelectorAll('canvas')[1],experiments.dirtyImage(km,n,size));
      stage.querySelector('p').textContent='特征角尺度 '+experiments.angle(km).toFixed(1)+' 微角秒 · '+n+' 个方向';
      output('km',fmt(km)+' km');
    }
  };
}
function bars(values,ceiling,ref,limit=0){
  const height=138,y=v=>height-height*v/ceiling,w=480/values.length;
  const path=(v,color)=>`<path d="M0 ${y(v)}h480" fill="none" stroke="${color}" stroke-width="1.8" stroke-dasharray="5 4"/>`;
  return `<svg class="bars" viewBox="0 -5 480 145" aria-hidden="true" preserveAspectRatio="none">
    ${[0,1,2,3,4].map(n=>path(ceiling*n/4,'#ffffff26')).join('')}
    ${values.map((v,k)=>`<rect x="${w*k+.55}" y="${y(v)}" width="${w-1.1}" height="${height-y(v)}" rx="1" fill="${!limit&&v<ref?'#476182':'#ff904e'}"/>`).join('')}
    ${path(ref,'#fff')}${limit?path(limit,'#57dbff'):''}</svg>`;
}
function storm(i){
  return {
    form:range('threshold','风速阈值',5,50,i===1?35:25)
      +choices('order','样本顺序',[[0,'原始'],[1,'由低到高']],i?1:0),
    draw({stage,field,output}){
      const threshold=Number(field('threshold').value);
      output('threshold',threshold+' m/s');
      const {hits,percent}=experiments.exceedance(threshold);
      const values=experiments.speeds.slice();
      if(field('order').value==='1')values.sort((a,b)=>a-b);
      stage.innerHTML=words(percent+'%',hits+' / '+values.length+' 个样本达标')+bars(values,50,threshold)
        +`<p>橙色柱达到或超过白线所示的阈值 · 模拟风速</p>`;
    }
  };
}
function compute(i){
  return {
    form:range('duty','每个沙箱的繁忙时间',1,100,i===2?25:5)
      +choices('sync','任务开始时间',[[0,'均匀错峰'],[1,'同步突发']],i===1?1:0),
    draw({stage,field,output}){
      const duty=Number(field('duty').value);
      const {bins,mean,peak}=experiments.loadProfile(380000,duty,field('sync').value==='1');
      output('duty',duty+'%');
      stage.innerHTML=words(fmt(peak)+' 核','峰值需求 · 平均 '+fmt(mean)+' 核')
        +bars(bins,380000,mean,i===2?100000:0)
        +`<p>白线为均值 · ${i===2?'蓝线为 10 万核容量，峰值超出 '+fmt(Math.max(peak-100000,0))+' 核':'100 个时间片，峰值是均值的 '+Number((peak/mean).toFixed(2))+' 倍'}</p>`;
    }
  };
}
function mobile(i){
  return {
    form:range('percent','补看率',0,100,[20,60,10][i])+range('full','直接读图耗时',400,1350,900,10),
    draw({stage,field,output}){
      const percent=Number(field('percent').value),ms=Number(field('full').value);
      const {full,preview,extra,threshold}=timing(percent,ms),total=preview+extra;
      output('percent',percent+'%');output('full',full+' ms');
      const band=(text,value,extra=0)=>`<div class="band"><span>${text}</span><strong>${value+extra} ms</strong>
        <div><i style="width:${100*value/1350}%"></i><i style="width:${100*extra/1350}%"></i></div></div>`;
      const delta=Math.abs(full-total);
      stage.innerHTML=band('直接读高清图',full)+band('先看缩略图 · 平均',preview,extra)
        +(i===2?`<div class="dots" aria-hidden="true">${Array.from({length:100},(_,j)=>`<i class="${j>=100-percent?'slow':''}"></i>`).join('')}</div><p>100 次中有 ${percent} 次补看 · 第 95 次为 ${percent>5?1350:250} ms</p>`:
        `<p>${delta?'先看缩略图平均'+(total<full?'节省 ':'多花 ')+delta+' ms':'两种方案一样快'} · 分界点 ${(100*threshold).toFixed(1)}%</p>`);
    }
  };
}

export function grade(rule,cases){
  return cases.map(n=>({n,expected:n>=3,actual:[n>3,n===4,n>=3][rule]}));
}
function evaluate(i){
  return {
    form:choices('rule','候选程序',[[0,'超过 3 件'],[1,'仅 4 件'],[2,'至少 3 件']],i===1?1:0)
      +(i===2?toggle('reveal','揭开留出的两条测试'):
        `<fieldset><legend>额外测试</legend>${toggle('three','买 3 件')}${toggle('five','买 5 件')}</fieldset>`),
    draw({stage,field}){
      const rule=Number(field('rule').value),rows=[1,4];
      if(i===2){if(field('reveal').checked)rows.push(3,5);}
      else{if(field('three').checked)rows.push(3);if(field('five').checked)rows.push(5);}
      const outcomes=grade(rule,rows),pass=a=>a.filter(r=>r.actual===r.expected).length;
      const main=i===2?outcomes.slice(0,2):outcomes;
      const label=v=>v?'打折':'原价';
      stage.innerHTML=words(Math.round(100*pass(main)/main.length)+'%',i===2?'旧题通过率 · 留出集 '+(outcomes.length>2?pass(outcomes.slice(2))+' / 2':'未揭开'):'已选测试通过率')
        +`<table><thead><tr><th>购买量</th><th>正确答案</th><th>程序输出</th><th>结果</th></tr></thead>
        <tbody>${outcomes.map(r=>`<tr><td>${r.n} 件</td><td>${label(r.expected)}</td><td>${label(r.actual)}</td>
          <td>${r.expected===r.actual?'<span class="ok">通过</span>':'<span class="miss">错误</span>'}</td></tr>`).join('')}</tbody></table>`;
    }
  };
}
const labs={chip,sky,storm,compute,mobile,eval:evaluate};
export function mountPractice(form,track,index){
  const lab=labs[track](index);
  form.innerHTML=`<div class="stage"></div><div class="knobs">${lab.form}<button type="reset">恢复初始设置</button></div>`;
  const draw=()=>lab.draw({
    stage:form.querySelector('.stage'),
    field:name=>form.elements.namedItem(name),
    output:(id,text)=>{form.querySelector('[data-value="'+id+'"]').textContent=text;}
  });
  form.oninput=draw;
  form.onreset=()=>{form.querySelector('.stage').replaceChildren();requestAnimationFrame(draw);};
  form.onsubmit=e=>e.preventDefault();
  draw();
}
