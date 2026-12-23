import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { profiles } from "../js/chip-paths.mjs";
import { coreDiagram, networkDiagram } from "../js/chip-diagram.mjs";

const { items, updated } = JSON.parse(readFileSync(new URL("../data/architectures.json",import.meta.url)));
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

test("All simulation steps light real connections and point to a catalogue entry",()=>{
  for(const [key,p] of Object.entries(profiles)){
    assert.ok(chips.has(p.chip),key);
    assert.equal(new URL(p.url).protocol,"https:");
    const svg=key==="cloud"?networkDiagram():coreDiagram(p.names);
    assert.doesNotMatch(svg,/NaN|undefined/);
    for (const [part,name] of p.names.entries()){
      assert.ok(svg.includes('aria-label="查看 '+name+'"'), key+" "+name);
      assert.ok(p.steps.some(s=>s.parts.includes(part)),key+" unused "+name);
    }
    for(const s of p.steps){
      assert.ok(s.parts.length>=2);
      for(const [i,dest] of s.parts.slice(1).entries()){
        const line=s.parts[i]+"-"+dest;
        assert.ok(svg.includes('data-line="'+line+'"'),key+" "+s.label+" "+line);
      }
    }
  }
});

test("Matrix to vector handoff distinguishes coupled and separate Ascend cores",()=>{
  const route=k=>profiles[k].steps[4].route;
  assert.match(route("a2"),/L0C → Fixpipe → GM → UB/);
  assert.equal(route("atlas"),"L0C → UB");
});
