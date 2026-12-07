import { test } from "node:test";
import assert from "node:assert/strict";
import {
  PHASES, TAUGHT, UNTAUGHT, parseEmbLine, phasePlan, prototypes, score, takeToRedo, tally, wilson,
  type QueryRecord, type TeachRecord,
} from "../src/device/mic-bench.ts";

const unit = (i: number, noise = 0, j = (i + 1) % 64) => {
  const v = new Array(64).fill(0);
  v[i] = 1;
  v[j] = noise;
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
};
const teachRecord = (word: string, axis: number): TeachRecord => ({
  type: "teach", word, takes: Array.from({ length: 8 }, (_, k) => unit(axis, 0.05 * (k % 3))), consistency: [], redone: 0, quietRetakes: 0,
  peaks: [], ms: { frontend: [], encoder: [] }, at: "",
});
const queryRecord = (word: string, taught: boolean, embedding: number[]): QueryRecord => ({
  type: "query", phase: "use", index: 0, word, taught, embedding, peak: 0.2, ms: { frontend: 40, encoder: 187 }, at: "",
});

test("the firmware's EMB line parses to the label, level, timings and 64 numbers", () => {
  const values = Array.from({ length: 64 }, (_, i) => (i === 3 ? "1.000000" : "0.000000"));
  const e = parseEmbLine(`EMB tower_fan 0.2154 40.31 186.70 ${values.join(",")}\r`);
  assert.equal(e.label, "tower_fan");
  assert.equal(e.peak, 0.2154);
  assert.equal(e.frontendMs, 40.31);
  assert.equal(e.encoderMs, 186.7);
  assert.equal(e.embedding.length, 64);
  assert.equal(e.embedding[3], 1);
  assert.throws(() => parseEmbLine("EMB x 0.1 1 2 0.5,0.5"), /64 numbers/);
  assert.throws(() => parseEmbLine("AUDIO x 16000 abc"), /Not an EMB line/);
});

test("each test phase asks every word the planned number of times, in a fixed order, never twice in a row", () => {
  for (const phase of ["use", "far", "noise", "guest"] as const) {
    const plan = phasePlan(phase);
    const spec = PHASES[phase];
    assert.equal(plan.length, TAUGHT.length * spec.taught + UNTAUGHT.length * spec.untaught);
    for (const w of TAUGHT) assert.equal(plan.filter((p) => p.word === w && p.taught).length, spec.taught, w);
    for (const w of UNTAUGHT) assert.equal(plan.filter((p) => p.word === w && !p.taught).length, spec.untaught, w);
    plan.forEach((p, i) => {
      assert.equal(p.index, i);
      if (i > 0) assert.notEqual(p.word, plan[i - 1].word, `${phase} repeats ${p.word} at ${i}`);
    });
    assert.deepEqual(phasePlan(phase), plan, "the same order every run, so a stopped test resumes");
  }
});

test("teaching redoes the least consistent take only when it is below the Core2's limit", () => {
  const good = Array.from({ length: 8 }, (_, k) => Float32Array.from(unit(0, 0.1 * (k % 2))));
  assert.equal(takeToRedo(good).index, -1);
  const oneOff = good.map((t, k) => (k === 5 ? Float32Array.from(unit(9)) : t));
  assert.equal(takeToRedo(oneOff).index, 5);
});

test("scoring follows the Core2's rule: right, wrong, not sure, and untaught words accepted", () => {
  const protos = prototypes([teachRecord("lamp", 0), teachRecord("fan", 10), teachRecord("heater", 20)]);
  const outcomes = score(protos, [
    queryRecord("lamp", true, unit(0)), // right
    queryRecord("fan", true, unit(10, 0.1)), // right
    queryRecord("heater", true, unit(0)), // says heater, sounds exactly like lamp: wrong word
    queryRecord("heater", true, unit(30)), // far from everything: not sure (low score)
    queryRecord("banana", false, unit(40)), // untaught, rejected
    queryRecord("chicken", false, unit(10)), // untaught, accepted as fan
  ], 0.787, 0.06);
  assert.deepEqual(outcomes.map((o) => o.answer), ["lamp", "fan", "lamp", null, null, "fan"]);
  assert.equal(outcomes[3].decision.reason, "low-similarity");
  assert.deepEqual(tally(outcomes), { taught: 4, right: 2, wrong: 1, notSure: 1, picked: 2, untaught: 2, falseAccepts: 1 });
  // Fewer takes: the prototype from the first 3 takes is still the same direction here.
  assert.equal(prototypes([teachRecord("lamp", 0)], 3).get("lamp")![0] > 0.99, true);
});

test("the Wilson interval brackets the observed rate and stays inside 0..1", () => {
  const [lo, hi] = wilson(68, 72);
  assert.ok(lo < 68 / 72 && 68 / 72 < hi);
  assert.ok(Math.abs(lo - 0.865) < 0.01 && Math.abs(hi - 0.978) < 0.01);
  assert.deepEqual(wilson(0, 30).map((x) => x >= 0 && x <= 1), [true, true]);
  assert.equal(wilson(0, 30)[0], 0);
});
