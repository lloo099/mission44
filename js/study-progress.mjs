import {lessons} from './study-data.mjs';

const prefix='mission717.study.';
const ids=new Set(lessons.map(l=>l.id));
const memory=new Map();
let persistent=true;
export function setting(key,value){
  const item=prefix+key;
  if(value!==undefined){
    memory.set(item,value);
    try{localStorage.setItem(item,value);}catch{persistent=false;}
  }
  if(persistent)try{return localStorage.getItem(item);}catch{persistent=false;}
  return memory.get(item);
}

export function nextUnit(done,last){
  const at=lessons.findIndex(l=>l.id===last);
  const ordered=at<0?lessons:[...lessons.slice(at),...lessons.slice(0,at)];
  return ordered.find(l=>!done.has(l.id)) || ordered[0];
}
export function progress(){
  const done=new Set([...ids].filter(id=>setting('done.'+id)==='1'));
  const last=setting('recent');
  const next=nextUnit(done,last);
  const count=done.size, total=ids.size;
  const action=count===total?'复习课程':ids.has(last)||count?'继续学习':'开始学习';
  return {done,last,next,count,total,action,persistent};
}
export function onProgress(update){
  addEventListener('storage',e=>{if(!e.key||e.key.startsWith(prefix))update()});
  addEventListener('pageshow',e=>{if(e.persisted)update()});
}
export function homeProgress(){
  const root=document.getElementById('study-start');
  function paint(){
    const {count,total,next,action}=progress();
    root.querySelector('progress').max=total;
    root.querySelector('progress').value=count;
    root.querySelector('small').textContent=count+' / '+total;
    root.querySelector('[data-topic]').textContent=next.number+'　'+next.title;
    root.querySelector('[data-go]').textContent=action;
    root.querySelector('.next-study').href='learn.html#lesson/'+next.id;
    root.hidden=false;
  }
  paint();onProgress(paint);
}
