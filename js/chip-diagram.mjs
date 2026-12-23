// Coordinates illustrate a logical data path, not a physical floor plan.
const repeat=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('');
const iso=(u,v,z=0)=>[420+(u-v)*1.14,242+(u+v)*.52-z].map(n=>+n.toFixed(2));
const plane=(u,v,z)=>`matrix(1.14 .52 -1.14 .52 ${iso(u,v,z).join(' ')})`;
const path=(points,attrs='')=>`<path d="M${points.join('L')}" ${attrs}/>`;
const colors={memory:'#69c7ff',math:'#ff964b',vector:'#59e4ce',control:'#b2a6ff'};
const defs=`<defs>
  <linearGradient id="silicon" x2=".8" y2="1"><stop stop-color="#354965"/><stop offset=".5" stop-color="#112237"/><stop offset="1" stop-color="#2d445c"/></linearGradient>
  <radialGradient id="heat"><stop stop-color="#ff8734" stop-opacity=".7"/><stop offset="1" stop-color="#ff7920" stop-opacity="0"/></radialGradient>
  <pattern id="pads" width="10" height="10" patternUnits="userSpaceOnUse"><rect x="2" y="2" width="5" height="5" rx=".7" fill="#85b9f4" opacity=".14"/></pattern>
  <pattern id="logic" width="14" height="14" patternUnits="userSpaceOnUse"><path d="M0 1h12v8h-12zM5 1v7M1 12h9" fill="none" stroke="#cbeaff" stroke-width=".8" opacity=".5"/></pattern>
</defs>`;
function slab(u,v,w,z,h,color,fill){
  const r=w/2,a=iso(u-r,v+r,z),b=iso(u+r,v+r,z),c=iso(u+r,v-r,z);
  const low=p=>[p[0],p[1]+h];
  return `<g stroke="${color}" stroke-width=".75" stroke-linejoin="round">
    ${path([a,b,c,low(c),low(b),low(a),a],'fill="#071324"')}
    ${path([a,b,low(b),low(a),a],`fill="${color}" fill-opacity=".28"`)}
    ${path([b,c,low(c),low(b),b],`fill="${color}" fill-opacity=".08"`)}
    <rect transform="${plane(u,v,z)}" x="${-r}" y="${-r}" width="${w}" height="${w}" fill="${fill}"/>
  </g>`;
}
function board(){
  const traces=repeat(4,q=>`<g transform="rotate(${q*90})">
    ${repeat(38,i=>{
      const x=i*7.7-144,y=-180-(i*17%49);
      return `<path d="M${x},-152V${y}l-22,-22v-115" stroke="#639bdd" stroke-width="${i%6?.7:1.7}" opacity="${.16+(i%4)*.05}"/><circle cx="${x-22}" cy="${y-22}" r="1.5" fill="#9bc5fb" opacity=".45"/>`;
    })}</g>`);
  const pins=repeat(4,q=>`<g transform="rotate(${q*90})">
    <path d="M-141 -148h285" stroke="#afd4ff" stroke-width="6" stroke-dasharray="2.5 3.5" opacity=".8"/>
    <path d="M-44 -83h84" stroke="#89afd8" stroke-width="12" stroke-dasharray="4 3" opacity=".66"/>
    ${repeat(16,i=>`<path d="M${i*4-31} -145v26l26 26v34" stroke="#80bcff" stroke-width=".7" opacity=".53"/>`)}
    <path d="M-149 -130v-19h19" stroke="#ebf6ff" stroke-width="2"/></g>`);
  return `<g fill="none" transform="${plane(0,0,-16)}">${traces}</g>
    ${slab(0,0,312,-10,6,'#426187','#10192d')}
    ${slab(0,0,312,-5,5,'#6a97c5','#10192d')}
    ${slab(0,0,312,0,5,'#90b5db','url(#silicon)')}
    <g transform="${plane(0,0,0)}" fill="none">
      <rect x="-147" y="-147" width="294" height="294" fill="url(#pads)" stroke="#466286"/>
      <rect x="-143" y="-143" width="286" height="286" stroke="#8bb2dd" stroke-width=".6"/>
      <path stroke="#91baff" opacity=".45" d="M-144 -52H144M-144 52H144M-52 -144V144M52 -144V144"/>
      ${pins}
    </g>`;
}
function unit(u,v,size,type,style){
  const color=colors[type],r=size/2,stack=style==='stack',math=style==='grid',h=math?32:stack?33:17;
  const n=math?8:style==='lane'?6:4,cell=(size-8)/n;
  const cells=repeat(n,i=>repeat(n,j=>{
    const dx=-r+4+cell*i,dy=-r+4+cell*j,opacity=.35+((i*27+j*13+i*j*9)%17)*.038;
    return `<rect x="${dx}" y="${dy}" width="${cell-1.25}" height="${cell-1.25}" rx=".5" fill="${color}" fill-opacity="${opacity}" stroke="${math?'#ffe7bf':color}" stroke-width=".55"/>`;
  }));
  const dies=stack?repeat(5,i=>slab(u,v,size,5+i*6,4,color,'#112c4b')):slab(u,v,size,h-6,h-6,color,'#161f31');
  return `${math?`<ellipse cx="${iso(u,v)[0]}" cy="${iso(u,v)[1]}" rx="158" ry="83" fill="url(#heat)"/>`:''}
    ${slab(u,v,size+5,3,5,'#688aae','#0e1421')}
    ${dies}
    ${slab(u,v,size,h,6,color,'#081522')}
    <g transform="${plane(u,v,h)}">
      <rect x="${-r}" y="${-r}" width="${size}" height="${size}" fill="${color}" fill-opacity=".55" stroke="${color}" stroke-width="1.6"/>
      <rect x="${3-r}" y="${3-r}" width="${size-6}" height="${size-6}" fill="${math?'#862e0c':'#091c32'}" stroke="${color}" stroke-width=".9"/>
      ${cells}
      ${math?'':`<rect x="${3-r}" y="${3-r}" width="${size-6}" height="${size-6}" fill="url(#logic)"/>`}
      ${style==='lane'?repeat(5,i=>`<path d="M${-r+3} ${3-r+(i+1)*cell}h${size-6}" stroke="#0b1e34" stroke-width="2.7"/>`):''}
    </g>`;
}
// u, v, width, material, detail, label x/y, attachment x/y
const layout=[
  [-107,0,76,'memory','stack',148,128,251,151],
  [-107,-107,64,'memory','cache',253,56,401,96],
  [0,-107,74,'memory','lane',665,126,589,163],
  [0,0,91,'math','grid',628,217,498,211],
  [107,0,74,'memory','cache',674,310,593,279],
  [107,107,66,'vector','lane',235,371,383,345],
  [0,107,74,'vector','cache',166,305,241,283],
];
function label(key,text,x,y,ax,ay){
  const left=x<420,d=left?1:-1;
  return `<g class="die-label" data-part="${key}">
    ${path([[x+8*d,y],[ax-Math.abs(y-ay)*d-9*d,y],[ax-9*d,ay],[ax,ay]],'stroke="currentColor" fill="none" stroke-width="1.4"')}
    <circle cx="${ax}" cy="${ay}" r="4.2" fill="currentColor" stroke="#102036" stroke-width="2"/>
    <text x="${x}" y="${y+6}" text-anchor="${left?'end':'start'}" fill="currentColor">${text}</text></g>`;
}
function header(title){
  return `<svg id="arch-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 435" role="group" aria-label="${title}，选择部件查看步骤"><title>${title}</title>${defs}`;
}
function ribbon(a,b,points){
  const [x,y]=points.at(-1),[u,v]=points.at(-2);
  const angle=Math.atan2(y-v,x-u)*180/Math.PI;
  return `<g class="flow-line" data-line="${a}-${b}" fill="none" stroke-linecap="round">
    ${path(points,'stroke="#603019" stroke-width="7" opacity=".8"')}
    ${path(points,'stroke="#ff8a37" stroke-width="4.2"')}
    ${path(points,'class="pulse" stroke="#fff6c5" stroke-width="4.1" stroke-dasharray="7 25"')}
    <path transform="translate(${x} ${y}) rotate(${angle})" d="M7 0 -7 -7 -4 0 -7 7Z" fill="#fff1b8" stroke="#d75916" stroke-width="1.3"/>
  </g>`;
}
export function coreDiagram(names){
  const parts=layout.map(([u,v,w,t,s],i)=>
    `<g class="die" data-part="${i}" role="button" tabindex="0" aria-label="查看 ${names[i]}">
      <title>${names[i]}</title>${unit(u,v,w,t,s)}</g>`);
  const links=[[0,1],[1,2],[2,3],[3,4],[4,6],[6,5],[6,0],[4,0],[4,5],[5,0],[5,6],[0,6],[1,3],[0,2],[3,6],[2,6],[6,3]];
  return header('计算单元与存储之间的数据流')+board()+
    `<g fill="none" stroke="#6497d5" stroke-width="6" opacity=".44">${links.slice(0,7).map(([a,b])=>path([iso(...layout[a].slice(0,2)),iso(...layout[b].slice(0,2))])).join('')}</g>`+
    [1,0,2,3,4,6,5].map(i=>parts[i]).join('')+
    links.map(([a,b])=>{
      const center=i=>iso(...layout[i].slice(0,2),i===0||i===3?32:17);
      const bend=({'4-0':[257,219],'2-6':[615,288],'4-6':[420,313],'5-0':[187,247],'5-6':[368,283],'1-3':[362,148],'0-2':[420,147]})[a+'-'+b];
      return ribbon(a,b,[center(a),...(bend?[bend]:[]),center(b)]);
    }).join('')+layout.map((row,i)=>label(i,names[i],...row.slice(5))).join('')+'</svg>';
}
// Each island is a logical workload pool, not a specific number of chips.
export function networkDiagram(){
  const cluster=(u,v,t)=>repeat(4,i=>unit(u+(i%2-.5)*44,v+(Math.floor(i/2)-.5)*44,34,t,'cache'));
  const nodes=[[-93,0,'memory','Prefill'],[0,-93,'control','KV 池'],[0,0,'math','UB'],[93,0,'memory','Decode'],[0,93,'vector','Experts']];
  const pos=i=>iso(...nodes[i].slice(0,2),24);
  return header('CloudMatrix384 逻辑通信图')+board()+
    nodes.map(([u,v,t,name],i)=>`<g class="die" data-part="${i}" role="button" aria-label="查看 ${name}" tabindex="0">${i===2?unit(0,0,63,t,'grid'):cluster(u,v,t)}</g>`).join('')+
    [[0,2],[2,1],[1,2],[2,3],[3,2],[2,4],[4,2]].map(([a,b])=>ribbon(a,b,[pos(a),pos(b)])).join('')+
    [[131,115,281,151],[700,116,560,151],[176,218,355,213],[707,314,585,279],[146,315,258,285]].map((row,i)=>label(i,nodes[i][3],...row)).join('')+'</svg>';
}
