import { test } from "node:test";
import assert from "node:assert/strict";
import * as tf from "@tensorflow/tfjs";
import { buildPrototype, decide, dot } from "../src/fewshot/matcher.ts";
import { summarize } from "../src/fewshot/metrics.ts";
import { dtwDistance } from "../src/fewshot/dtw.ts";
import { applyOverride } from "../src/encoder/cli.ts";
import { isHeldOut, loadEncoderConfig } from "../src/encoder/config.ts";
import { ge2eLoss, tripletLoss, createLossState } from "../src/encoder/losses.ts";
import { createEncoder, describeModel, forward, l2Normalize } from "../src/encoder/model.ts";

await tf.setBackend("cpu");

test("prototype is the re-normalised mean of the enrolment embeddings", () => {
  const emb = Float32Array.from([1, 0, 0, 1, -1, 0]); // three 2-d rows
  const p = buildPrototype(emb, 2, [0, 1]);
  assert.ok(Math.abs(p[0] - Math.SQRT1_2) < 1e-6 && Math.abs(p[1] - Math.SQRT1_2) < 1e-6);
  assert.ok(Math.abs(dot(emb, 2, p, 2) - Math.SQRT1_2) < 1e-6);
});

test("decision rule: threshold, margin, explicit unknown", () => {
  assert.deepEqual(decide([0.9, 0.5, 0.2], 0.7, 0.1).status, "recognized");
  assert.equal(decide([0.9, 0.5], 0.7, 0.1).index, 0);
  assert.equal(decide([0.6, 0.5], 0.7, 0.1).reason, "low-similarity");
  assert.equal(decide([0.82, 0.8], 0.7, 0.1).reason, "ambiguous"); // never guess between two close names
  assert.equal(decide([], 0.7, 0.1).reason, "empty-vocabulary");
  assert.equal(decide([0.75], 0.7, 0.1).status, "recognized"); // single word: no runner-up
});

test("metrics: threshold set by unknown scores, errors split into substitution and rejection", () => {
  const known = [
    { best: 0.9, second: 0.1, correct: true },
    { best: 0.8, second: 0.1, correct: false },
    { best: 0.3, second: 0.1, correct: true },
  ];
  const unknown = Array.from({ length: 100 }, (_, i) => ({ best: i / 200, second: 0 })); // 0 … 0.495
  const s = summarize(1, known, unknown, [0.05]);
  assert.equal(s.closedSetAccuracy, 2 / 3);
  const p = s.points[0];
  assert.ok(p.far <= 0.05);
  assert.ok(Math.abs(p.correctAccept - 1 / 3) < 1e-9);
  assert.ok(Math.abs(p.substitution - 1 / 3) < 1e-9);
  assert.ok(Math.abs(p.falseReject - 1 / 3) < 1e-9);
});

test("DTW: identical sequences have zero distance; time-stretched copies stay close", () => {
  const a = { frames: 4, mfcc: new Float32Array(4 * 13).map((_, i) => Math.sin(i)) };
  assert.equal(dtwDistance(a, a), 0);
  const stretched = { frames: 8, mfcc: new Float32Array(8 * 13).map((_, i) => a.mfcc[Math.floor(i / 26) * 13 + (i % 13)]) };
  const other = { frames: 4, mfcc: new Float32Array(4 * 13).map((_, i) => Math.cos(3 * i)) };
  assert.ok(dtwDistance(a, stretched) < dtwDistance(a, other));
});

test("held-out words and their variants never reach training", () => {
  const config = loadEncoderConfig();
  for (const w of ["house", "houses", "housed", "marvin", "dogs", "jabba", "stopped", "learning"]) assert.ok(isHeldOut(w, config), w);
  for (const w of ["kitchen", "lamp", "fan", "coffee", "housekeeping", "onion"]) assert.ok(!isHeldOut(w, config), w);
});

test("--set overrides nested config values and rejects unknown keys", () => {
  const config = loadEncoderConfig();
  applyOverride(config, "model.embeddingDim=32");
  applyOverride(config, "training.loss=triplet");
  assert.equal(config.model.embeddingDim, 32);
  assert.equal(config.training.loss, "triplet");
  assert.throws(() => applyOverride(config, "model.nope=1"), /unknown config key/);
});

test("encoder: output shape, unit length, and the size budget", () => {
  const config = loadEncoderConfig();
  const params = createEncoder(config.model, 1);
  const out = tf.tidy(() => l2Normalize(forward(params, tf.randomNormal([3, 49, 40, 1]) as tf.Tensor4D, null)));
  assert.deepEqual(out.shape, [3, config.model.embeddingDim]);
  const norms = tf.tidy(() => out.square().sum(1).sqrt().arraySync() as number[]);
  for (const n of norms) assert.ok(Math.abs(n - 1) < 1e-4);
  const { params: count, macs } = describeModel(config.model);
  assert.ok(count < 100_000, `${count} weights`); // < 100 KB as int8
  assert.ok(macs < 6e6, `${macs} MACs`); // ESP32 latency budget
});

test("losses: well-separated words score lower than shuffled ones", () => {
  const words = 4;
  const clips = 3;
  // Each word's clips cluster tightly around their own axis.
  const separated = tf.tidy(() => {
    const rows: number[][] = [];
    for (let w = 0; w < words; w++) for (let c = 0; c < clips; c++) rows.push(Array.from({ length: 8 }, (_, d) => (d === w ? 1 : 0) + 0.05 * Math.sin(7 * w + 3 * c + d)));
    return l2Normalize(tf.tensor2d(rows));
  });
  const shuffled = tf.tidy(() => tf.gather(separated, tf.tensor1d([0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11], "int32")) as tf.Tensor2D);
  const state = createLossState("ge2e", 8, 0, 1);
  const lowGe2e = ge2eLoss(separated, words, clips, state).arraySync() as number;
  const highGe2e = ge2eLoss(shuffled, words, clips, state).arraySync() as number;
  assert.ok(lowGe2e < highGe2e, `ge2e ${lowGe2e} vs ${highGe2e}`);
  const lowTriplet = tripletLoss(separated, words, clips, 0.3).arraySync() as number;
  const highTriplet = tripletLoss(shuffled, words, clips, 0.3).arraySync() as number;
  assert.equal(lowTriplet, 0);
  assert.ok(highTriplet > 0.3);
});

test("triplet loss: the memory-light loop equals the all-triples formula", () => {
  const words = 5;
  const clips = 4;
  const n = words * clips;
  const emb = tf.tidy(() => l2Normalize(tf.randomNormal([n, 8], 0, 1, "float32", 7) as tf.Tensor2D));
  const margin = 0.3;
  const fast = tripletLoss(emb, words, clips, margin).arraySync() as number;
  // Reference: enumerate every (anchor, positive, negative) triple.
  const e = emb.arraySync() as number[][];
  const d = (a: number, b: number) => 1 - e[a].reduce((s, v, i) => s + v * e[b][i], 0);
  let sum = 0;
  let count = 0;
  for (let a = 0; a < n; a++) {
    for (let p = 0; p < n; p++) {
      if (p === a || Math.floor(p / clips) !== Math.floor(a / clips)) continue;
      for (let q = 0; q < n; q++) {
        if (Math.floor(q / clips) === Math.floor(a / clips)) continue;
        const c = Math.max(0, d(a, p) - d(a, q) + margin);
        sum += c;
        if (c > 0) count++;
      }
    }
  }
  assert.ok(Math.abs(fast - sum / count) < 1e-4, `${fast} vs ${sum / count}`);
});
