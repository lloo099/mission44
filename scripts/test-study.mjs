import test from 'node:test';
import assert from 'node:assert/strict';
import {existsSync,readFileSync} from 'node:fs';
import {tracks,lessons,terms,studyItems} from '../js/study-data.mjs';
import {nextUnit} from '../js/study-progress.mjs';
import {multiply,grade} from '../js/study-labs.mjs';

const local=path=>new URL('../'+path,import.meta.url);
const ids=lessons.map(l=>l.id);
test('study routes, bookmarks, quiz hints and links stay complete',()=>{
  assert.equal(new Set(tracks.map(t=>t.id)).size,6);
  assert.equal(new Set(ids).size,18);
  assert.equal(new Set(terms.map(t=>t.name)).size,36);
  assert.equal(studyItems.length,terms.length+ids.length+2);
  for(const key of ['href','id'])assert.equal(new Set(studyItems.map(item=>item[key])).size,studyItems.length);
  for(const track of tracks)assert(existsSync(local('assets/frontier/'+track.art+'-sm.webp')),track.title);
  for(const l of lessons){
    const [question,options,answer,reason]=l.quiz;
    assert(question&&l.title&&l.body&&l.try&&l.hint&&l.hint!==reason&&reason&&options[answer],l.id);
    assert.equal(new Set(options).size,3);
    assert.equal(terms.filter(t=>t.unit===l).length,2);
    assert(studyItems.some(item=>item.href==='learn.html#lesson/'+l.id&&item.id==='lesson-'+l.id));
    const [path,fragment]=l.link.split('#');
    assert(existsSync(local(path)),l.link);
    if(path.startsWith('reads/'))assert(readFileSync(local(path),'utf8').includes('id="'+fragment+'"'),l.link);
  }
  for(const t of terms){
    assert(t.name&&t.meaning&&t.en);
    assert(studyItems.some(item=>item.id==='term-'+t.id&&item.href==='learn.html#terms/'+t.id));
  }
});
test('resume unfinished lesson, advance, wrap, review and ignore an obsolete location',()=>{
  assert.equal(nextUnit(new Set(),null),lessons[0]);
  assert.equal(nextUnit(new Set(),'unknown'),lessons[0]);
  assert.equal(nextUnit(new Set(),ids[7]),lessons[7]);
  assert.equal(nextUnit(new Set([ids[7],ids[8]]),ids[7]),lessons[9]);
  assert.equal(nextUnit(new Set([ids.at(-1),ids[0]]),ids.at(-1)),lessons[1]);
  assert.equal(nextUnit(new Set(ids),ids[7]),lessons[7]);
});
test('matrix cell selection, multiplication and activation match the quiz',()=>{
  assert.deepEqual(multiply(1,1,false).result,[4,-3,1,-7]);
  assert.deepEqual(multiply(1,1,true).result,[4,0,1,0]);
  for(let x=-3;x<=4;x++)for(let k=0;k<4;k++){
    const {i,j,raw}=multiply(x,k,false);
    assert.equal(i,k<2?0:2);
    assert.equal(j,k%2);
    assert.deepEqual(raw,[2*x+2,x-4,1,-7]);
  }
});
test('three candidates pass the original checks but only the correct one passes the holdout',()=>{
  const score=(rule,cases)=>grade(rule,cases).filter(r=>r.expected===r.actual).length;
  assert.deepEqual([0,1,2].map(rule=>score(rule,[1,4])),[2,2,2]);
  assert.deepEqual([0,1,2].map(rule=>score(rule,[3,5])),[1,0,2]);
});
