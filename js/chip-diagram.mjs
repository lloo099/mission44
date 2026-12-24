// An orthographic 3D renderer. Geometry is in x/z package coordinates and y is height.
// Static faces and the animated packet layer are separate so a paused camera is cheap.
export const materials={
  memory: ['#62c4ff',.39,'存储'],cache:['#7bacff',.16,'缓冲'],
  matrix: ['#ff9346',.31,'矩阵计算'],compute:['#ff9e59',.27,'计算'],
  vector: ['#47e4c7',.21,'向量处理'],control:['#c4a2ff',.19,'控制'],
  io: ['#6cdbcf',.15,'输入输出'],link:['#50e6ec',.19,'互连'],
  cpu: ['#caafff',.28,'通用计算'],network:['#85bcff',.59,'计算节点'],
  wafer: ['#ffc06e',.15,'晶圆']
};
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
const rad=Math.PI/180;
const lerp=(a,b,t)=>a+(b-a)*t;
const mix=(a,b,t)=>[lerp(a[0],b[0],t),lerp(a[1],b[1],t)];
const cold='#689ccf';
const home={yaw:42,pitch:32,zoom:1,explode:0,panX:0,panY:0};

// Screen projection has an invertible ground plane at every supported elevation.
export function camera(width,height,o){
  const co=Math.cos(o.yaw*rad),si=Math.sin(o.yaw*rad);
  const up=Math.sin(o.pitch*rad),front=Math.cos(o.pitch*rad);
  const size=Math.min(width*(width<500 ? .86 : .80),height/(.15+up+.14*o.explode))/4.83*o.zoom;
  const ox=width*(.5+o.panX),oy=height*(.5+o.panY)+size*(.06+.30*o.explode)*front;
  return {
    size,
    depth:(x,z)=>x*si+z*co,
    project:(x,y,z)=>[ox+size*(x*co-z*si),oy+size*((x*si+z*co)*up-y*front)],
    plane:(ctx,x,y,z)=>ctx.transform(size*co,size*si*up,-size*si,size*co*up,...[ox+size*(x*co-z*si),oy+size*((x*si+z*co)*up-y*front)])
  };
}
function line(ctx,points,stroke,thick=1,fill){
  ctx.beginPath();ctx.moveTo(...points[0]);
  for(let i=1;i<points.length;i++)ctx.lineTo(...points[i]);
  if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=thick;ctx.stroke();}
}
function circle(ctx,p,r,fill){
  ctx.beginPath();ctx.arc(...p,r,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();
}
function gradient(c,a,b,...stops){
  const g=c.createLinearGradient(...a,...b);
  stops.forEach((color,i)=>g.addColorStop(i/(stops.length-1),color));
  return g;
}
function rect(x,z,w,d,cut=.025){
  const l=x-w/2,r=x+w/2,t=z-d/2,b=z+d/2;
  return [[l+cut,t],[r-cut,t],[r,t+cut],[r,b-cut],[r-cut,b],[l+cut,b],[l,b-cut],[l,t+cut]];
}
function disk(x,z,r){
  return Array.from({length:48},(_,i)=>[x+r*Math.cos(i*Math.PI/24),z+r*Math.sin(i*Math.PI/24)]);
}
function prism(ctx,cam,foot,base,top,color,skin,contours) {
  const map=y=>foot.map(([x,z])=>cam.project(x,y,z));
  const high=map(top),low=map(base);
  for(let i=0;i<high.length;i++){
    const j=(i+1)%high.length;
    if(high[j][0]>=high[i][0])continue;
    const left=high[j][1]<high[i][1];
    const face=[low[i],low[j],high[j],high[i]];
    const shade=gradient(ctx,low[i],high[i],'#061220',left?'#273a51':'#0c1c30','#122438');
    line(ctx,face,'#08121d',.65,shade);
    line(ctx,face,color+'67',.7,color+(left?'3c':'17'));
    if(contours)contours.push(face);
  }
  line(ctx,high,color+'ca',.9,skin);
  if(contours)contours.push(high);
  return high;
}
function texture(width,draw){
  const canvas=document.createElement('canvas');
  canvas.width=canvas.height=width;
  const c=canvas.getContext('2d');
  const scale=width/512;
  c.scale(scale,scale);
  draw(c);
  return canvas;
}
function substrate(scope){
  return texture(1024,c=>{
    const back=scope==='系统'?'#13334a':scope==='板卡'?'#113d40':'#172a44';
    c.fillStyle=gradient(c,[0,0],[512,512],'#365674',back,'#0a182f',back,'#15263c');
    c.fillRect(0,0,512,512);
    for(let x=19;x<500;x+=9)for(let y=19;y<500;y+=9){
      c.fillStyle=(x+y)%3?'#a2bded32':'#a2bded1f';c.fillRect(x,y,3,3);
    }
    c.translate(256,256);
    for(let side=0;side<4;side++){
      c.rotate(Math.PI/2);
      for(let i=-48;i<=48;i++){
        const x=i*5,z=-222+Math.abs(i*13)%32;
        c.fillStyle=i%6?'#91b2d7':'#ffbe70';
        c.fillRect(x,-253,2.6,8);
        if(i%2===0){
          const dx=x<0?17:-17;
          line(c,[[x,-242],[x,z],[x+dx,z+17],[x+dx,z+48]],'#8cb4e37a',1);
          circle(c,[x+dx,z+48],1.6,'#c2dbf6a6');
        }
      }
      for(let i=-4;i<=4;i++){
        line(c,[[i*3,-238],[i*3,-184],[i*3+30,-154],[i*3+30,-83],[i*3+44,-69]],'#5480b4',1.1);
        line(c,[[i*3-101,-217],[i*3-101,-170],[i*3-77,-146],[i*3-77,-78],[i*3-61,-62]],'#588dc6',1.1);
      }
      for(const x of [-156,156]){
        for(let i=0;i<6;i++){
          c.fillStyle='#071121';c.fillRect(x+6*i-12,-94,5,12);
          c.fillStyle='#a7b9cf';c.fillRect(x+6*i-12,-94,4,2);c.fillRect(x+6*i-12,-85,4,2);
        }
      }
      line(c,[[-249,-226],[-249,-249],[-226,-249]],'#dbedff',3);
      line(c,[[-243,-242],[243,-242]],'#98bcda',1.2);
    }
    if(scope==='板卡'){
      c.fillStyle='#152c34';c.fillRect(-210,216,400,40);
      for(let i=0;i<65;i++){
        if(i===13)continue;
        c.fillStyle=gradient(c,[0,219],[0,254],'#d98d45','#ffdb87','#cd874a');
        c.fillRect(-204+i*6,221,4.4,34);
      }
    }
  });
}
function chipSkin(type,tint){
  return texture(512,c=>{
    c.fillStyle=gradient(c,[0,0],[400,512],tint,'#142a43',tint,'#112038',tint);
    c.fillRect(0,0,512,512);
    c.fillStyle='#06172a';c.fillRect(10,10,492,492);
    const grid=(cols,rows,gap)=>{
      const w=464/cols,h=464/rows;
      for(let i=0;i<cols;i++)for(let j=0;j<rows;j++){
        const x=24+w*i,y=24+h*j;
        c.fillStyle=tint;c.globalAlpha=.28+((i*7+j*13+i*j*5+7)%17)*.036;
        c.fillRect(x,y,w-gap,h-gap);c.globalAlpha=1;
        c.strokeStyle=tint;c.lineWidth=1.6;c.strokeRect(x,y,w-gap,h-gap);
        c.fillStyle='#e6f7ff66';c.fillRect(x+2,y+2,w-gap-3,2);
        c.fillStyle='#0921366e';
        for(let t=7;t<h-gap-3;t+=6)c.fillRect(x+4,y+t,w-gap-7,2.7);
      }
    };
    if(type==='matrix'||type==='wafer'){
      c.fillStyle='#84300e';c.fillRect(16,16,480,480);
      grid(type==='wafer'?13:8,type==='wafer'?13:8,5);
    }else if(type==='vector'||type==='io')grid(8,2,8);
    else if(type==='cache')grid(2,6,7);
    else if(type==='memory')grid(4,2,9);
    else if(type==='compute')grid(4,4,8);
    else if(type==='cpu')grid(3,2,11);
    else if(type==='network')grid(2,3,14);
    else grid(5,5,7);
    if(type==='control'||type==='link'||type==='cpu'){
      c.fillStyle='#112537';c.fillRect(162,162,188,188);c.lineWidth=6;c.strokeStyle=tint;c.strokeRect(167,167,178,178);
      for(let i=0;i<8;i++)line(c,[[188,187+i*19],[239,187+i*19],[253,201+i*19],[325,201+i*19]],tint,4);
    }
    c.fillStyle=gradient(c,[0,0],[369,510],'#ffffff50','#cfffff08','#0a0a421c','#fff8d526');
    c.fillRect(0,0,512,512);
  });
}
function mapTexture(ctx,cam,tex,x,z,y,w,d,face){
  ctx.save();line(ctx,face);ctx.clip();
  cam.plane(ctx,x,y,z);
  ctx.drawImage(tex,-w/2,-d/2,w,d);
  ctx.restore();
}

function drawBoard(ctx,cam,profile,skin){
  const system=profile.scope==='系统', card=profile.scope==='板卡';
  const shape=rect(0,0,3.43,3.43,system ? .03 : .11);
  // Copper traces fanning out from the package are decorative.
  ctx.save();cam.plane(ctx,0,-.23,0);
  for(let q=0;q<4;q++){
    ctx.rotate(Math.PI/2);
    for(let i=-14;i<=14;i++){
      const x=i*.11,z=-1.87-((i+17)*19%23)*.017;
      line(ctx,[[x,-1.66],[x,z],[x+.21,z-.21],[x+.21,-4]],'#568fd335',.008);
      circle(ctx,[x,z],.012,'#82bdf56b');
    }
  }
  ctx.restore();
  ctx.save();ctx.shadowColor='#02050b';ctx.shadowBlur=19;ctx.shadowOffsetY=10;
  line(ctx,shape.map(([x,z])=>cam.project(x,-.15,z)),null,0,'#06111b');
  ctx.restore();
  const edge=card?'#53c7b9':cold;
  prism(ctx,cam,shape,-.2,-.12,edge,'#12253a');
  prism(ctx,cam,shape,-.11,-.07,'#dca068','#182437');
  const top=prism(ctx,cam,shape,-.06,0,edge,'#17263c');
  mapTexture(ctx,cam,skin,0,0,0,3.43,3.43,top);
  line(ctx,[...top,top[0]],'#a9ceea',1.2);
  ctx.save();cam.plane(ctx,0,.006,0);
  for(let tier=0;tier<2;tier++){
    for(let i=-1;i<=1;i++){
      for(let j=-2;j<=2;j++){
        line(ctx,[[i+j*.027,-1.35],[i+j*.027,1.35]],system?'#85c7fb88':'#71b5ff77',.011);
      }
    }
    ctx.rotate(Math.PI/2);
  }
  ctx.restore();
}

function geometry(p,cam,spread,focused){
  const {slot,type}=p;
  const [tint,h]=materials[type],x=(slot%3-1)*(1.04+.12*spread),z=(Math.floor(slot/3)-1)*(1.04+.12*spread);
  const base=.043+spread*(slot===4 ? .74 : .34)+(focused ? .13 : 0);
  const w=(slot===4 ? .94 : .80)*(type==='io' ? .72 : 1),d=(slot===4 ? .94 : .80)*(type==='vector'||type==='cache' ? .78 : 1);
  const y=base+h;
  return {...p,x,z,w,d,y,base,tint,anchor:cam.project(x,y,z),depth:cam.depth(x,z),faces:[]};
}
function drawPart(ctx,cam,p,skin,highlight,focused){
  const {x,z,w,d,y,base,type,faces}=p,tint=p.tint;
  const outline=(w,d)=>type==='wafer'?disk(x,z,w*.5):rect(x,z,w,d);
  const shape=outline(w+.045,d+.045);
  const mount=shape.map(([a,b])=>cam.project(a,.014,b));
  ctx.save();ctx.shadowColor='#000b';ctx.shadowBlur=9;ctx.shadowOffsetY=6;
  line(ctx,mount,'#57708d',1,'#0b182a');
  ctx.restore();
  if(base>.08){
    ctx.setLineDash([3,4]);
    for(let j=0;j<4;j++){
      const [a,b]=shape[Math.floor(j*shape.length/4)];
      line(ctx,[cam.project(a,.02,b),cam.project(a,base,b)],tint+'98',1);
    }
    ctx.setLineDash([]);
  }
  if(highlight){
    ctx.save();ctx.shadowColor=focused?'#fff':'#ff8a23';ctx.shadowBlur=18;
    line(ctx,mount,'#ffb966',2,'#ff8b3a50');ctx.restore();
  }
  prism(ctx,cam,shape,base-.036,base,'#88a7c5','#334b63',faces);
  const stack=type==='memory'?5:type==='network'?7:1;
  const layers=type==='compute'||type==='network'?2:1;
  const blocks=[];
  for(let i=0;i<layers;i++)for(let j=0;j<layers;j++){
    const sw=w/layers,sd=d/layers;
    const bx=x+(i-(layers-1)/2)*sw,bz=z+(j-(layers-1)/2)*sd;
    blocks.push({bx,bz,bw:sw-.027,bd:sd-.027});
  }
  blocks.sort((a,b)=>cam.depth(a.bx,a.bz)-cam.depth(b.bx,b.bz));
  for(const {bx,bz,bw,bd} of blocks){
    const foot=type==='wafer'?disk(bx,bz,bw/2):rect(bx,bz,bw,bd,.016);
    const h=(y-base)/stack;
    for(let i=0;i<stack;i++){
      const hi=base+h*(i+1);
      prism(ctx,cam,foot,hi-h,hi-.018,tint,'#112942',faces);
    }
    const top=prism(ctx,cam,foot,y-.018,y,tint,'#202d46',faces);
    mapTexture(ctx,cam,skin,bx,bz,y,bw,bd,top);
    if(highlight){
      ctx.save();ctx.shadowColor=focused?'#ffffff':'#ffac52';ctx.shadowBlur=focused?9:5;
      line(ctx,top,focused?'#fff': '#ffcd80',focused?2:1.35,focused?'#ffffff21':'#ffce780d');
      ctx.restore();
    }else line(ctx,[...top,top[0]],tint,1);
  }
}
function inside(p,[x,y]){
  let yes=false;
  for(let i=0,j=p.length-1;i<p.length;j=i++){
    const [a,b]=p[i],[u,v]=p[j];
    if((b>y)!==(v>y)&&x<(u-a)*(y-b)/(v-b)+a)yes=!yes;
  }
  return yes;
}

// Divide labels between the two margins and keep every button reachable at any camera angle.
export function arrange(parts,width,height){
  const ordered=[...parts].sort((a,b)=>a.anchor[0]-b.anchor[0]||a.slot-b.slot);
  const mid=Math.ceil(ordered.length/2);
  const margin=width<480?16:20;
  const results=[];
  for(const [i,group] of [ordered.slice(0,mid),ordered.slice(mid)].entries()){
    group.sort((a,b)=>a.anchor[1]-b.anchor[1]);
    const gap=Math.min(width<480?37:54,(height-2*margin)/(group.length-1));
    let y=margin;
    group.forEach((p,j)=>{
      y=clamp(height/2+(p.anchor[1]-height/2)*1.32,y,height-margin-gap*(group.length-1-j));
      results.push({p,y,left:i===0});
      y+=gap;
    });
  }
  return results;
}
function drawLabels(ctx,buttons,parts,width,height){
  const pad=width<480?5:15;
  for(const {p,y,left} of arrange(parts,width,height)){
    const {el,w}=buttons.get(p.slot);
    const x=left?pad:width-w-pad;
    el.style.transform=`translate3d(${x}px,${Math.round(y)}px,0) translateY(-50%)`;
    const start=left?x+w:x;
    const [u,v]=p.anchor;
    if((left&&u<start)||(!left&&u>start))continue;
    const points=[[start,y],[start+(u-start)*.42,y],[u,v]];
    const color=el.classList.contains('lit')?'#ffc07b':'#bddaf5';
    line(ctx,points,'#03091d98',2.8);
    line(ctx,points,color+'cc',1);
    circle(ctx,p.anchor,width>500?4:2.8,'#061a30');
    circle(ctx,p.anchor,width>500?2.5:1.7,color);
  }
}
function connections(route,parts,cam){
  const paths=[];
  for(let i=0;i<route.length-1;i++){
    const a=parts.get(route[i]),b=parts.get(route[i+1]);
    const dx=b.x-a.x,dz=b.z-a.z,len=Math.hypot(dx,dz);
    const points=[];
    for(let j=0;j<=36;j++){
      const t=j/36,s=Math.sin(t*Math.PI);
      const curve=len>1.55 ? .29 : .082;
      points.push(cam.project(lerp(a.x,b.x,t)-dz/len*s*curve,
        lerp(a.y,b.y,t)+.035+s*(.16+.10*len),
        lerp(a.z,b.z,t)+dx/len*s*curve));
    }
    paths.push(points);
  }
  return paths;
}
function traffic(ctx,width,height,paths,progress){
  ctx.clearRect(0,0,width,height);
  const f=clamp(width/740,.64,1.4);
  ctx.lineCap='round';ctx.lineJoin='round';
  paths.forEach((points,i)=>{
    line(ctx,points,'#651f0799',7*f);
    ctx.shadowColor='#ff6b19';ctx.shadowBlur=f*10;
    line(ctx,points,'#ff832e',3.6*f);
    ctx.shadowBlur=0;
    line(ctx,points,'#ffecc6',1.15*f);
    const n=points.length-1;
    for(let k=0;k<2;k++){
      const t=((progress*.00053+k*.5+i*.47)%1)*n;
      const at=Math.floor(t);
      const p=mix(points[at],points[at+1],t-at);
      circle(ctx,p,6*f,'#ffd49769');circle(ctx,p,3*f,'#ffffea');
    }
    const p=points[n-2],q=points[n-4];
    ctx.save();ctx.translate(...p);ctx.rotate(Math.atan2(p[1]-q[1],p[0]-q[0]));
    ctx.scale(f,f);line(ctx,[[6,0],[-7,5],[-5,0],[-7,-5]],'#c54d10',1,'#fffcca');ctx.restore();
  });
}

export function mountModel(root,profile,onSelect,onChange){
  const canvas=root.querySelector('canvas'),stream=root.querySelector('.packets');
  const ctx=canvas.getContext('2d'),overlay=stream.getContext('2d');
  const options={...home},buttons=new Map(),skins=new Map(),board=substrate(profile.scope);
  const pointers=new Map(),abort=new AbortController();
  let width=0,height=0,ratio=0,models=[],paths=[],route=[],picked=-1,progress=0,raf=0,anim=null,dragged=false,labels=true;
  const listen=(el,key,fn,opts={})=>el.addEventListener(key,fn,{...opts,signal:abort.signal});
  for(const part of profile.parts.values()){
    if(!skins.has(part.type))skins.set(part.type,chipSkin(part.type,materials[part.type][0]));
    const el=document.createElement('button');
    el.className='model-label';el.dataset.part=part.slot;
    el.setAttribute('aria-label','查看部件 '+part.name);
    el.textContent=part.name;
    el.title=part.name;
    root.appendChild(el);
    buttons.set(part.slot,{el,w:0});
  }
  function repaint(){
    raf=0;
    if(!width||!height)return;
    const cam=camera(width,height,options);
    ctx.clearRect(0,0,width,height);
    drawBoard(ctx,cam,profile,board);
    models=[...profile.parts.values()].map(part=>geometry(part,cam,options.explode,part.slot===picked))
      .sort((a,b)=>a.depth-b.depth);
    for(const part of models)drawPart(ctx,cam,part,skins.get(part.type),route.includes(part.slot),picked===part.slot);
    if(labels)drawLabels(ctx,buttons,models,width,height);
    paths=connections(route,new Map(models.map(p=>[p.slot,p])),cam);
    traffic(overlay,width,height,paths,progress);
    onChange(options,labels);
  }
  function request(){if(!raf)raf=requestAnimationFrame(repaint);}
  function resize(){
    const w=root.clientWidth,h=root.clientHeight;
    if(!w||!h)return;
    const dpr=Math.min(devicePixelRatio||1,2,2500/w);
    // Setting canvas.width even to the current value clears the frame.
    if(width===w && height===h && ratio===dpr)return;
    width=w;height=h;ratio=dpr;
    for(const layer of [canvas,stream]){
      layer.width=Math.round(width*ratio);layer.height=Math.round(height*ratio);
      layer.getContext('2d').scale(ratio,ratio);
    }
    for(const btn of buttons.values())btn.w=btn.el.offsetWidth;
    if(raf)cancelAnimationFrame(raf);
    repaint();
  }
  const observer=new ResizeObserver(resize);
  observer.observe(root);
  resize();
  function zoom(amount){options.zoom=clamp(amount,.65,2.4);request();}
  function rotate(dx,dy){
    options.yaw=(options.yaw+dx+3600)%360;
    options.pitch=clamp(options.pitch+dy,18,89);
    request();
  }
  function setCamera(action){
    cancelAnimationFrame(anim);
    switch(action){
      case 'reset':Object.assign(options,home);labels=true;break;
      case 'top':options.yaw=0;options.pitch=89;options.panX=options.panY=0;break;
      case 'out':zoom(options.zoom/1.16);break;
      case 'in':zoom(options.zoom*1.16);break;
      case 'rotate':rotate(45,0);break;
      case 'labels':labels=!labels;break;
      case 'split':{
        const start=options.explode,target=start<.5?1:0,t0=performance.now();
        if(matchMedia('(prefers-reduced-motion: reduce)').matches){options.explode=target;break;}
        const move=now=>{
          const t=clamp((now-t0)/340,0,1);
          options.explode=lerp(start,target,t*t*(3-2*t));
          request();if(t<1)anim=requestAnimationFrame(move);
        };
        anim=requestAnimationFrame(move);break;
      }
    }
    for(const b of buttons.values())b.el.hidden=!labels;
    if(labels)for(const b of buttons.values())b.w=b.el.offsetWidth;
    request();
  }
  function hit(e){
    const box=canvas.getBoundingClientRect(),point=[e.clientX-box.left,e.clientY-box.top];
    for(let i=models.length-1;i>=0;i--){
      if(models[i].faces.some(face=>inside(face,point)))return models[i].slot;
    }
    return -1;
  }
  listen(canvas,'pointerdown',e=>{
    if(e.button!==0)return;
    canvas.setPointerCapture(e.pointerId);
    const x=e.clientX,y=e.clientY;
    pointers.set(e.pointerId,{x,y,x0:x,y0:y});
    dragged=pointers.size>1;canvas.style.cursor='grabbing';
  });
  listen(canvas,'pointermove',e=>{
    const old=pointers.get(e.pointerId);
    if(!old){if(e.pointerType==='mouse')canvas.style.cursor=hit(e)>=0?'pointer':'grab';return;}
    const x=e.clientX,y=e.clientY,dx=x-old.x,dy=y-old.y;
    if(!dragged&&Math.hypot(x-old.x0,y-old.y0)<4)return;
    dragged=true;
    if(pointers.size===2){
      const b=[...pointers.values()].find(v=>v!==old);
      const prev=Math.hypot(old.x-b.x,old.y-b.y);
      if(prev>5)zoom(options.zoom*Math.hypot(x-b.x,y-b.y)/prev);
    }
    if(e.shiftKey||pointers.size===2){
      options.panX=clamp(options.panX+dx/width/pointers.size,-.42,.42);
      options.panY=clamp(options.panY+dy/height/pointers.size,-.42,.42);
      request();
    }else rotate(dx*260/width,dy*98/height);
    old.x=x;old.y=y;
  });
  listen(canvas,'pointerup',e=>{
    if(!pointers.delete(e.pointerId))return;
    canvas.style.cursor='grab';
    if(!dragged){
      const part=hit(e);
      if(part!==-1)onSelect(part);
    }
  });
  for(const name of ['pointercancel','lostpointercapture'])listen(canvas,name,e=>pointers.delete(e.pointerId));
  listen(canvas,'wheel',e=>{
    if(!e.ctrlKey&&!e.metaKey&&document.activeElement!==canvas&&!root.closest('.enlarged'))return;
    e.preventDefault();zoom(options.zoom*Math.exp(-clamp(e.deltaY,-90,90)*.003));
  },{passive:false});
  listen(canvas,'keydown',e=>{
    const key=e.key;
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','Home','+','=','-'].includes(key))return;
    e.preventDefault();e.stopPropagation();
    if(key==='Home')setCamera('reset');
    else if(key==='-'||key==='+'||key==='=')setCamera(key==='-'?'out':'in');
    else rotate(key==='ArrowLeft'?-10:key==='ArrowRight'?10:0,key==='ArrowUp'?5:key==='ArrowDown'?-5:0);
  });
  return {
    setCamera,
    highlight(sequence,focus=-1){
      route=sequence;picked=focus;progress=0;
      for(const [slot,{el}] of buttons){
        el.classList.toggle('lit',sequence.includes(slot));
        el.setAttribute('aria-pressed',String(slot===picked));
      }
      request();
    },
    animate(time){
      if(!width||Math.abs(time-progress)<30)return;
      progress=time;traffic(overlay,width,height,paths,time);
    },
    destroy(){observer.disconnect();abort.abort();cancelAnimationFrame(raf);cancelAnimationFrame(anim);}
  };
}
