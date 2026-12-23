(()=>{
  'use strict';
  const $=selector=>document.querySelector(selector);
  const page=document.body.dataset.page;
  const form=$('#settings');
  const fmt=x=>x.toLocaleString('en-US');
  const write=(id,value)=>{ $('#'+id).textContent=value; };
  const info=message=>write('takeaway',message);
  let original=false, sky;

  function paintRing(km,n) {
    const canvas=$('#image');
    const size=canvas.width;
    const ctx=canvas.getContext('2d');
    const data=ctx.createImageData(size,size);
    if(original && !sky) sky=experiments.sky(size);
    const frame=original?sky:experiments.dirtyImage(km,n,size);
    let max=0;
    for(const f of frame) if(f>max) max=f;
    const colors=[[2,2,3],[76,11,12],[195,46,7],[252,113,11],[255,191,67],[255,249,211]];
    for(let i=0;i<frame.length;i++){
      const v=Math.max(0,frame[i]/max)**.9*5;
      const f=Math.min(4,Math.floor(v));
      for(let j=0;j<3;j++) data.data[4*i+j]=colors[f][j]+(v-f)*(colors[f+1][j]-colors[f][j]);
      data.data[4*i+3]=255;
    }
    ctx.putImageData(data,0,0);
    write('image-label',original?'合成原图':'直接重建');
    canvas.setAttribute('aria-label',original?'合成的非对称圆环':`${n} 个方向，最长投影基线 ${km} 公里，直接反变换重建图`);
    $('#original').setAttribute('aria-pressed',String(original));
    write('original',original?'返回重建图':'查看合成原图');
    const c=$('#sampling').getContext('2d');
    c.clearRect(0,0,132,132);
    c.strokeStyle='#ffffff44'; c.lineWidth=2;
    c.beginPath();c.arc(66,66,62,0,2*Math.PI);c.stroke();
    c.strokeStyle='#ff914e'; c.lineWidth=1.6;
    for(let k=0;k<n;k++){
      const a=(k+.15)*Math.PI/n;
      const x=62*km/12500*Math.cos(a),y=62*km/12500*Math.sin(a);
      c.beginPath();c.moveTo(66-x,66-y);c.lineTo(66+x,66+y);c.stroke();
    }
  }
  function updateRing(){
    const km=+$('#km').value, n=+form.elements.directions.value;
    const a=experiments.angle(km);
    write('angle',a.toFixed(1));
    write('km-label',fmt(km)+' km');
    paintRing(km,n);
    if(original) return info('这里显示输入模型。切回重建图，比较暗区和亮环的形状。');
    if(a>42) info('当前特征尺度大于亮环直径。拉长基线，观察中央暗区的变化。');
    else if(n<=3) info('同样的最长基线，只有三个采样方向时出现了明显条纹。');
    else info('现在的特征尺度约为亮环直径的 '+Math.round(a/42*100)+'%。减少采样方向，比较图中条纹。');
  }
  function chart(values,ceiling,ref,isWeather){
    const w=478,h=248,x=80,y=32,dx=w/values.length;
    const scale=v=>y+h-h*v/ceiling;
    const ticks=isWeather?[0,.2,.4,.6,.8,1]:[0,.25,.5,.75,1];
    const grid=ticks.map(p=>{
      const yPos=scale(ceiling*p);
      return `<path d="M${x} ${yPos}h${w}" stroke="#ffffff21"/><text x="${x-9}" y="${yPos+5}" text-anchor="end">${isWeather || p===0 ? fmt(ceiling*p) : (ceiling*p/10000)+"万"}</text>`;
    }).join('');
    const bars=values.map((v,i)=>`<rect x="${x+i*dx+.6}" y="${scale(v)}" width="${dx-1.2}" height="${h*v/ceiling}" rx="1" fill="${isWeather&&v<ref?'#5a7188':'#ff863f'}"><title>${i+1} · ${fmt(v)} ${isWeather?'m/s':'核'}</title></rect>`).join('');
    $('#chart').innerHTML=`<svg viewBox="0 0 575 316" width="100%" fill="#c0c6cf" font-size="14" font-family="sans-serif" aria-hidden="true">
      <text x="${x}" y="15">${isWeather?'风速 (m/s)':'核数'}</text>${grid}${bars}
      <path d="M${x} ${scale(ref)}h${w}" stroke="white" stroke-width="2" stroke-dasharray="6 5"/>
      <text x="${x}" y="306">${isWeather?'第 1 个样本':'周期开始'}</text>
      <text x="${x+w}" y="306" text-anchor="end">${isWeather?'第 50 个样本':'周期结束'}</text>
      </svg>`;
  }
  function updateLoad(){
    const count=+$('#count').value,duty=+$('#duty').value;
    const sync=form.elements.schedule.value==='sync';
    const {mean,peak,bins}=experiments.loadProfile(count,duty,sync);
    write('count-label',fmt(count)); write('duty-label',duty+'%');
    write('peak',fmt(peak));write('mean',fmt(mean));
    chart(bins,count,mean,false);
    const message=sync?`同步时的峰值是周期均值的 ${+(100/duty).toFixed(2)} 倍。`:`此时每个时间片有 ${fmt(mean)} 个沙箱在忙，峰值等于均值。`;
    info(message);
    $('#chart').setAttribute('aria-label',message);
  }
  function updateWeather(){
    const threshold=+$('#threshold').value;
    const {hits,percent}=experiments.exceedance(threshold);
    const data=[...experiments.speeds];
    if(form.elements.order.value==='asc') data.sort((a,b)=>a-b);
    write('prob',percent);write('hits',hits);write('threshold-label',threshold+' m/s');
    chart(data,50,threshold,true);
    const message=`50 次模拟中有 ${hits} 次达到 ${threshold} m/s。这是样本频率，不能直接当作实际发生概率。`;
    info(message);
    $('#chart').setAttribute('aria-label',message);
  }
  const update={m87:updateRing,weather:updateWeather,sandboxes:updateLoad}[page];
  $('#original')?.addEventListener('click',()=>{ original=!original; update(); });
  let animation;
  function schedule(){
    original=false;
    cancelAnimationFrame(animation);
    animation=requestAnimationFrame(update);
  }
  form.addEventListener('input',schedule);
  form.addEventListener('reset',schedule);
  form.addEventListener('submit',e=>e.preventDefault());
  update();
})();
