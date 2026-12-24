import test from 'node:test';
import assert from 'node:assert/strict';
import {existsSync,readFileSync} from 'node:fs';
import vm from 'node:vm';

const read = file => readFileSync(new URL('../'+file,import.meta.url),'utf8');
const math=vm.runInNewContext(read('js/experiments.js')+'\nexperiments');
test('1.3 mm fringe spacing and coverage are independent controls',()=>{
  assert.equal(math.angle(12000).toFixed(1),'22.3');
  assert.equal(math.angle(6000),2*math.angle(12000));
  const coarse=math.dirtyImage(12000,3,64);
  const full=math.dirtyImage(12000,24,64);
  const sky=math.sky(64);
  for(const frame of [coarse,full,sky]) assert(frame.every(Number.isFinite));
  const contrast=arr=>arr[32*64+32]/Math.max(...arr);
  assert(contrast(full)<.2);
  assert(contrast(math.dirtyImage(2000,24,64))>.85);
  const noise=a=>a.slice(0,64*10).reduce((n,x)=>n+Math.abs(x),0)/Math.max(...a);
  assert(noise(coarse)>noise(full));
});

test('constant work, different peak demand',()=>{
  const avg=math.loadProfile(380000,5,false);
  const peak=math.loadProfile(380000,5,true);
  assert.equal(avg.peak,19000);
  assert.equal(peak.peak,380000);
  assert.equal(avg.mean,peak.mean);
  assert.equal(math.loadProfile(380000,25,false).mean,95000);
  const total=series=>series.bins.reduce((a,b)=>a+b,0);
  assert.equal(total(peak),total(avg));
});

test('weather sample fraction includes the threshold and is monotone',()=>{
  assert.equal(math.speeds.length,50);
  assert.equal(math.exceedance(5).percent,100);
  assert.equal(math.exceedance(25).hits,34);
  assert.equal(math.exceedance(50).percent,0);
  for(let t=5;t<50;t++)assert(math.exceedance(t).hits>=math.exceedance(t+1).hits);
});

test('all articles share the site header, navigation and one theme control',()=>{
  const articles=JSON.parse(read('data/blog.json')).posts.filter(p=>p.read);
  for (const path of ['index.html','learn.html','research.html','m87.html','sandboxes.html','weather.html',...articles.map(p=>p.read)]){
    const html=read(path);
    const prefix=path.startsWith('reads/')?'../':'';
    assert(html.includes('href="'+prefix+'css/site.css'),path);
    assert(html.includes('src="'+prefix+'js/frontier.js'),path);
    assert(html.includes('class="wrap site-bar"'),path);
    assert.equal(html.match(/id="theme-toggle"/g)?.length,1,path);
    assert(!html.includes('fonts.googleapis.com'),path);
  }
});

test('public dashboard links still resolve and lab sources exist',()=>{
  const route=read('index.html').split('<script>')[1].split('</script>')[0];
  const sections=[...read('research.html').matchAll(/data-tab="([^"]+)"/g)].map(m=>m[1]);
  assert(sections.length>=10);
  for(const section of [...sections,'blog/dispatch-52-on-device-computer-use','labs','dispatches']){
    let redirected=null;
    const location={hash:'#'+section,search:'?ref=feed',replace:x=>{redirected=x;}};
    vm.runInNewContext(route,{location,addEventListener(){}});
    assert.equal(redirected,['labs','dispatches'].includes(section)?null:'research.html?ref=feed#'+section);
  }
  for (const file of ['index.html','learn.html','m87.html','sandboxes.html','weather.html']){
    for(const [,url] of read(file).matchAll(/(?:src|href|srcset)="([^"]+)"/g)){
      if(!url.startsWith('https://')) assert(existsSync(new URL('../'+url.split('#')[0],import.meta.url)),url);
    }
  }
});
