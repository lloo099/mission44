import test from "node:test";
import assert from "node:assert/strict";
import { visualCost, timing, replay } from "../js/dispatch-51.mjs";

test("Dispatch 51: global and cropped image budgets include both K and V", () => {
  const modes = [0, 1, 2].map(visualCost);
  assert.deepEqual(modes.map(m => m.base + m.crop), [1248, 312, 408]);
  assert.deepEqual(modes.map(m => m.mib), [136.5, 34.125, 44.625]);
});

test("Dispatch 51: both the retry rate and device timing can reverse the decision", () => {
  const savings = (percent, ms) => {
    const t = timing(percent, ms);
    return t.full - t.preview - t.extra;
  };
  assert.equal(savings(20), 430);
  assert.equal(savings(80), -230);
  assert.equal(savings(20, 400), -70);
  assert.equal(savings(20, 470), 0);
  assert.equal((timing(20).threshold * 100).toFixed(1), "59.1");
});

test("Dispatch 51: all versions face identical controls, including the cancellation", () => {
  for (const mode of [0,1,2]) {
    const rows = replay(mode);
    assert.deepEqual(rows.map(row => row.expected), ["15:30","15:30","追问"]);
    assert.deepEqual(rows.map(row => row.ok), [true, mode >= 1, mode === 2]);
  }
});
