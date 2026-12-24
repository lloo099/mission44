import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { aliases, buildProfiles, scenes } from "../js/chip-paths.mjs";
import { arrange, camera, materials } from "../js/chip-diagram.mjs";

const { items, updated } = JSON.parse(readFileSync(new URL("../data/architectures.json",import.meta.url)));
const profiles = buildProfiles(items);
const chips = new Map(items.map(c => [c.id,c]));

test("Every architecture has a unique permalink, four sections and HTTPS sources",()=>{
  assert.equal(chips.size,items.length);
  for(const c of items){
    assert.match(c.id,/^[a-z0-9-]+$/);
    assert.ok(Number.isInteger(c.year) && c.year<=Number(updated.slice(0,4)));
    for (const key of ["name","vendor","kind","title","compute","memory","fabric","takeaway"]) {
      assert.ok(c[key].trim(),c.id+" / "+key);
    }
    assert.ok(c.sources.length,c.id);
    for(const s of c.sources){
      assert.ok(s.title.trim());
      assert.equal(new URL(s.url).protocol,"https:");
    }
  }
});

test("Each catalogue item has a 3D model and every component is used",()=>{
  assert.deepEqual(new Set(Object.keys(scenes)),new Set(chips.keys()));
  for(const id of chips.keys())assert.equal(profiles[id].chip,id);
  for(const [key,p] of Object.entries(profiles)){
    assert.ok(chips.has(p.chip),key);
    assert.equal(new URL(p.url).protocol,"https:");
    assert.ok(p.scope.trim() && p.focus.trim(),key);
    assert.equal(p.parts.size,scenes[p.chip].nodes.length,key+" overlapping slots");
    assert.ok(p.parts.size>=2 && p.parts.size<=9,key);
    for(const [slot,part] of p.parts){
      assert.ok(Number.isInteger(slot) && slot>=0 && slot<=8,key);
      assert.ok(Object.hasOwn(materials,part.type),key+" "+part.type);
      assert.ok(part.name.trim() && part.info.trim(),key);
      assert.ok(p.steps.some(s=>s.parts.includes(slot)), key+" unused "+part.name);
    }
    assert.ok(p.steps.length>=2,key);
    for(const s of p.steps){
      assert.ok(s.label.trim() && s.title.trim() && s.body.trim() && s.route.trim(),key);
      assert.ok(s.parts.length>=2,key+" "+s.label);
      s.parts.forEach((slot,i)=>{
        assert.ok(p.parts.has(slot),key+" "+s.label+" missing "+slot);
        assert.notEqual(slot,s.parts[i-1],key+" "+s.label+" self-link");
      });
    }
  }
});

test("Saved walkthrough URLs and Ascend matrix handoffs remain distinct",()=>{
  assert.deepEqual(aliases,{a2:"davinci",hopper:"h100",mi300:"mi300x",tpu:"tpu-v4",cloud:"cloudmatrix384"});
  for(const id of Object.values(aliases))assert.ok(profiles[id]);
  assert.equal(profiles.atlas.chip,"davinci");
  assert.match(profiles[aliases.a2].steps[4].route,/L0C → Fixpipe → GM → UB/);
  assert.equal(profiles.atlas.steps[4].route,"L0C → UB");
});

const options={yaw:0,pitch:32,zoom:1,explode:0,panX:0,panY:0};
test("Camera orbit changes depth, height and scale independently",()=>{
  const cam=opts=>camera(640,380,{...options,...opts});
  const front=cam({}),side=cam({yaw:90});
  assert.ok(front.depth(0,1)>front.depth(1,0));
  assert.ok(side.depth(0,1)<side.depth(1,0));
  assert.ok(front.project(1,0,0)[0]>side.project(1,0,0)[0]);
  const rise=c=>c.project(0,0,0)[1]-c.project(0,1,0)[1];
  assert.ok(rise(front)>rise(cam({pitch:89})));
  assert.equal(cam({zoom:2}).size,front.size*2);
  assert.equal(cam({panX:.25}).project(0,0,0)[0],480);
});

test("Rotating or zooming keeps callouts separated on narrow screens",()=>{
  for(const [width,height] of [[282,207],[855,380]]){
    for(const yaw of [0,45,90,180,247,359]){
      const c=camera(width,height,{...options,yaw,zoom:2.4,panX:-.3});
      for(const p of Object.values(profiles)){
        const nodes=Array.from(p.parts.keys(),slot=>({slot,anchor:c.project(slot%3-1,.4,Math.floor(slot/3)-1)}));
        const labels=arrange(nodes,width,height);
        assert.equal(new Set(labels.map(l=>l.p.slot)).size,p.parts.size);
        for(const side of [true,false]){
          const column=labels.filter(l=>l.left===side);
          for(const [i,l] of column.entries()){
            assert.ok(l.y>=15 && l.y<=height-15);
            if(i)assert.ok(l.y-column[i-1].y>=34);
          }
        }
      }
    }
  }
});
