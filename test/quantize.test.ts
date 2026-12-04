import { test } from "node:test";
import assert from "node:assert/strict";
import * as tf from "@tensorflow/tfjs";
import { loadEncoderConfig } from "../src/encoder/config.ts";
import { createEncoder, forward, l2Normalize } from "../src/encoder/model.ts";
import { calibrate, foldBatchNorm, forwardFolded, quantizeWeights } from "../src/encoder/quantize.ts";

await tf.setBackend("cpu");

test("folding batch norm into the weights leaves the output unchanged", async () => {
  const params = createEncoder(loadEncoderConfig().model, 3);
  // Give every BN layer non-trivial statistics, as after training.
  let k = 0;
  for (const layer of [params.stem, ...params.blocks.flatMap((b) => [b.depthwise, b.pointwise])]) {
    const n = layer.gamma.shape[0];
    layer.gamma.assign(tf.randomUniform([n], 0.5, 1.5, "float32", k++));
    layer.beta.assign(tf.randomUniform([n], -0.3, 0.3, "float32", k++));
    layer.movingMean.assign(tf.randomUniform([n], -0.5, 0.5, "float32", k++));
    layer.movingVariance.assign(tf.randomUniform([n], 0.2, 2, "float32", k++));
  }
  const x = tf.randomNormal([4, 49, 40, 1], 0, 1, "float32", 99) as tf.Tensor4D;
  const reference = l2Normalize(forward(params, x, null)).arraySync() as number[][];
  const folded = await foldBatchNorm(params);
  const viaFolded = forwardFolded(folded, x).arraySync() as number[][];
  for (let i = 0; i < reference.length; i++) for (let d = 0; d < reference[i].length; d++) assert.ok(Math.abs(reference[i][d] - viaFolded[i][d]) < 1e-4);

  // int8 weights + calibrated int8 activations: close, but not identical.
  const quant = quantizeWeights(folded);
  const ranges = await calibrate(quant, [x.dataSync() as Float32Array]);
  const q = forwardFolded(quant, x, ranges).arraySync() as number[][];
  for (let i = 0; i < q.length; i++) {
    let cos = 0;
    for (let d = 0; d < q[i].length; d++) cos += q[i][d] * reference[i][d];
    assert.ok(cos > 0.95, `int8 embedding cosine ${cos}`);
  }
});
