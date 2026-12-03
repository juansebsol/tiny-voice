import assert from "node:assert/strict";
import { test } from "node:test";
import { configHash, loadConfig, SPLITS } from "../src/config.ts";
import { buildPlan } from "../src/generate/plan.ts";
import { Rng, seedFrom } from "../src/random.ts";

const config = loadConfig();

test("the same seed gives the same random sequence", () => {
  const a = new Rng(seedFrom(1337, "x"));
  const b = new Rng(seedFrom(1337, "x"));
  const c = new Rng(seedFrom(1338, "x"));
  const seqA = Array.from({ length: 5 }, () => a.next());
  assert.deepEqual(seqA, Array.from({ length: 5 }, () => b.next()));
  assert.notDeepEqual(seqA, Array.from({ length: 5 }, () => c.next()));
});

test("the default config is valid and every voice is in exactly one split", () => {
  const all = SPLITS.flatMap((s) => config.voices[s]);
  assert.equal(new Set(all).size, all.length);
});

test("the plan is deterministic and has the configured number of samples", () => {
  const plan = buildPlan(config);
  assert.deepEqual(plan, buildPlan(config));
  const total = config.classes.reduce((sum, c) => sum + c.samples, 0);
  assert.equal(plan.length, total);
  assert.equal(new Set(plan.map((s) => s.id)).size, plan.length, "ids are unique");
});

test("the plan never puts a speaker or a recording in two splits", () => {
  const plan = buildPlan({ ...config, tts: { ...config.tts, variantsPerRecording: 3 } });
  const splitOf = new Map<string, string>();
  for (const s of plan) {
    for (const key of [s.voice ?? "", s.recordingId]) {
      if (!key) continue;
      assert.equal(splitOf.get(key) ?? s.split, s.split, `${key} leaks across splits`);
      splitOf.set(key, s.split);
    }
  }
});

test("raising sample counts keeps existing sample ids (so resuming works)", () => {
  const small = buildPlan(config).map((s) => s.id);
  const bigger = buildPlan({ ...config, classes: config.classes.map((c) => ({ ...c, samples: c.samples * 2 })) });
  const biggerIds = new Set(bigger.map((s) => s.id));
  assert.ok(small.every((id) => biggerIds.has(id)));
  assert.equal(configHash(config), configHash({ ...config, classes: config.classes.map((c) => ({ ...c, samples: 1 })) }));
});

test("split proportions follow the voice proportions", () => {
  const plan = buildPlan(config).filter((s) => s.label === "lights_on");
  const total = SPLITS.reduce((n, s) => n + config.voices[s].length, 0);
  for (const split of SPLITS) {
    const expected = (config.voices[split].length / total) * plan.length;
    const actual = plan.filter((s) => s.split === split).length;
    assert.ok(Math.abs(actual - expected) <= config.voices[split].length, `${split}: ${actual} vs ~${expected.toFixed(0)}`);
  }
});
