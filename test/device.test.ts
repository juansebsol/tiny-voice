import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import type { DeviceModel } from "../src/device/engine.ts";
import { loadDeviceModel, saveDeviceModel } from "../src/device/model-file.ts";
import { loudestWindowStart, RECORD_SAMPLES, takeConsistency } from "../src/device/pipeline.ts";

test("model.json round-trips every weight and multiplier bit for bit", () => {
  const model: DeviceModel = {
    featureVersion: "logmel-v1",
    input: { scale: Math.fround(0.0123), zeroPoint: -7 },
    layers: [
      {
        name: "conv0", kind: "conv", inH: 49, inW: 40, inC: 1, outH: 25, outW: 20, outC: 3, kernelH: 3, kernelW: 3, strideH: 2, strideW: 2, padTop: 0, padLeft: 1,
        weights: Int8Array.from([-127, 0, 5, 127, -1, 64]),
        biasQ: Int32Array.from([-2147483648, 0, 2147483647]),
        multiplier: Float32Array.from([1e-7, 0.333333343, 3.4e38]),
        input: { scale: 0.5, zeroPoint: -128 },
        output: { scale: 0.25, zeroPoint: 3 },
      },
    ],
    poolScale: Math.fround(1 / 3),
    head: { inC: 3, outC: 2, weights: Int8Array.from([1, -2, 3, -4, 5, -6]), scales: Float32Array.from([0.1, 0.2]), bias: Float32Array.from([-0.5, Number.MIN_VALUE]) },
  };
  const dir = mkdtempSync(path.join(tmpdir(), "tv-model-"));
  try {
    const file = path.join(dir, "model.json");
    saveDeviceModel(file, model, { run: "r", checkpoint: "best", step: 1, threshold: 0.75, margin: 0.06 });
    const { model: back, info } = loadDeviceModel(file);
    assert.deepEqual(back, model);
    assert.equal(info.threshold, 0.75);
    assert.ok(back.layers[0].multiplier instanceof Float32Array && back.head.weights instanceof Int8Array);
  } finally {
    rmSync(dir, { recursive: true });
  }
});

test("the loudest 1 s window covers a word wherever it is in the 1.5 s recording", () => {
  for (const wordAt of [0, 3000, 7000, 12000]) {
    const audio = new Int16Array(RECORD_SAMPLES);
    for (let i = 0; i < audio.length; i++) audio[i] = (i * 7919) % 41 - 20; // quiet floor
    for (let i = wordAt; i < wordAt + 6000; i++) audio[i] = i % 2 ? 9000 : -9000;
    const start = loudestWindowStart(audio);
    assert.ok(start <= wordAt && start + 16000 >= wordAt + 6000, `word at ${wordAt}: window starts at ${start}`);
    assert.ok(start >= 0 && start + 16000 <= RECORD_SAMPLES);
  }
  assert.equal(loudestWindowStart(new Int16Array(16000)), 0);
});

test("take consistency singles out the take that doesn't match the others", () => {
  const unit = (v: number[]) => {
    const n = Math.hypot(...v);
    return Float32Array.from(v, (x) => x / n);
  };
  // Five takes, as in enrolment: four agree, one is a different word.
  const takes = [unit([1, 0.1, 0]), unit([1, 0, 0.1]), unit([1, 0.05, 0.05]), unit([0, 1, 0]), unit([1, 0.1, 0.1])];
  const c = takeConsistency(takes);
  for (const i of [0, 1, 2, 4]) assert.ok(c[i] > 0.9, `take ${i}: ${c[i]}`);
  assert.ok(c[3] < 0.2, `outlier: ${c[3]}`);
});
