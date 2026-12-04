/**
 * The acoustic encoder: a log-Mel spectrogram (49 × 40) in, a 64-number
 * "embedding" out.
 *
 * ARCHITECTURE (the shape of the network; fixed before training)
 *
 *   input 49×40×1
 *   stem   10×4 conv, stride 2           → 25×20×64   (looks at 200 ms × 4 Mel bands at once)
 *   block  depthwise 3×3 (stride 2) + pointwise 1×1 → 13×10×64
 *   block  depthwise 3×3 + pointwise    → 13×10×64
 *   block  depthwise 3×3 (stride 2) + pointwise → 7×5×128
 *   block  ×2 more at 7×5×128
 *   global average pool                 → 128
 *   dense                               → 64
 *   L2 normalise                        → 64 numbers on the unit sphere
 *
 * A "depthwise-separable" block splits an ordinary convolution in two: a 3×3
 * filter per channel (depthwise), then a 1×1 mix across channels (pointwise).
 * That costs ~8× fewer multiplications for nearly the same accuracy, which
 * is why it suits the ESP32. Each convolution is followed by batch
 * normalisation (BN) and ReLU. At export time BN folds into the convolution's
 * weights and costs nothing on the device.
 *
 * WEIGHTS (the numbers inside: ~60k of them; learned by training)
 * live in `EncoderParams` as named tensors, so checkpoints, inspection and
 * the C++ export can address each one by name.
 *
 * Because the output is L2-normalised, comparing two clips is just a dot
 * product (cosine similarity): 1 means identical direction, 0 unrelated.
 */
import type { Tensor, Tensor2D, Tensor4D, Variable } from "@tensorflow/tfjs";
import { tf } from "./gpu.ts";
import { FRAMES, MEL_BINS } from "../features/logmel.ts";
import type { ModelConfig } from "./config.ts";

const BN_EPSILON = 1e-3;
export const BN_MOMENTUM = 0.99;

export interface ConvBn {
  kernel: Variable;
  gamma: Variable;
  beta: Variable;
  movingMean: Variable;
  movingVariance: Variable;
}

export interface EncoderParams {
  config: ModelConfig;
  stem: ConvBn;
  blocks: { depthwise: ConvBn; pointwise: ConvBn; stride: number }[];
  head: { kernel: Variable; bias: Variable };
}

/** He-normal initialisation: keeps signal size stable through ReLU layers at the start of training. */
function convBn(name: string, shape: number[], fanIn: number, channels: number, seed: number): ConvBn {
  return {
    kernel: tf.variable(tf.randomNormal(shape, 0, Math.sqrt(2 / fanIn), "float32", seed), true, `${name}/kernel`),
    gamma: tf.variable(tf.ones([channels]), true, `${name}/gamma`),
    beta: tf.variable(tf.zeros([channels]), true, `${name}/beta`),
    movingMean: tf.variable(tf.zeros([channels]), false, `${name}/moving_mean`),
    movingVariance: tf.variable(tf.ones([channels]), false, `${name}/moving_variance`),
  };
}

let instance = 0;

export function createEncoder(config: ModelConfig, seed: number): EncoderParams {
  const prefix = `enc${instance++}`; // tf.js variable names must be unique per process
  const { stem } = config;
  const params: EncoderParams = {
    config,
    stem: convBn(`${prefix}/stem`, [stem.kernel[0], stem.kernel[1], 1, stem.filters], stem.kernel[0] * stem.kernel[1], stem.filters, seed),
    blocks: [],
    head: {
      kernel: tf.variable(tf.zeros([1]), true, `${prefix}/head/kernel`), // replaced below
      bias: tf.variable(tf.zeros([config.embeddingDim]), true, `${prefix}/head/bias`),
    },
  };
  let channels = stem.filters;
  config.blocks.forEach((b, i) => {
    params.blocks.push({
      depthwise: convBn(`${prefix}/block${i}/depthwise`, [3, 3, channels, 1], 9, channels, seed + 101 * (i + 1)),
      pointwise: convBn(`${prefix}/block${i}/pointwise`, [channels, b.filters], channels, b.filters, seed + 101 * (i + 1) + 1),
      stride: b.stride,
    });
    channels = b.filters;
  });
  params.head.kernel.dispose();
  params.head.kernel = tf.variable(
    tf.randomNormal([channels, config.embeddingDim], 0, Math.sqrt(1 / channels), "float32", seed + 7),
    true,
    `${prefix}/head/kernel`,
  );
  return params;
}

/** Every variable with a stable, instance-independent name (used by checkpoints and export). */
export function namedVariables(p: EncoderParams): [string, Variable][] {
  const out: [string, Variable][] = [];
  const add = (name: string, c: ConvBn) => {
    out.push([`${name}/kernel`, c.kernel], [`${name}/gamma`, c.gamma], [`${name}/beta`, c.beta]);
    out.push([`${name}/moving_mean`, c.movingMean], [`${name}/moving_variance`, c.movingVariance]);
  };
  add("stem", p.stem);
  p.blocks.forEach((b, i) => {
    add(`block${i}/depthwise`, b.depthwise);
    add(`block${i}/pointwise`, b.pointwise);
  });
  out.push(["head/kernel", p.head.kernel], ["head/bias", p.head.bias]);
  return out;
}

export function trainableVariables(p: EncoderParams): Variable[] {
  return namedVariables(p)
    .filter(([n]) => !n.includes("moving_"))
    .map(([, v]) => v);
}

/** Batch statistics captured during a training forward pass, to update the moving averages afterwards. */
export type BnStats = { layer: ConvBn; mean: Tensor; variance: Tensor }[];

function batchNorm(x: Tensor4D, layer: ConvBn, stats: BnStats | null): Tensor4D {
  if (stats) {
    const { mean, variance } = tf.moments(x, [0, 1, 2]);
    stats.push({ layer, mean: tf.keep(mean), variance: tf.keep(variance) });
    return x.sub(mean).mul(variance.add(BN_EPSILON).rsqrt().mul(layer.gamma)).add(layer.beta) as Tensor4D;
  }
  return x.sub(layer.movingMean).mul(layer.movingVariance.add(BN_EPSILON).rsqrt().mul(layer.gamma)).add(layer.beta) as Tensor4D;
}

/**
 * Forward pass. Returns the raw 64-d vector before normalisation; use
 * `l2Normalize` for the embedding. Pass `stats` while training (batch
 * statistics) and null for inference (moving averages, as on the device).
 */
export function forward(p: EncoderParams, input: Tensor4D, stats: BnStats | null): Tensor2D {
  let h = tf.conv2d(input, p.stem.kernel as Tensor4D, p.config.stem.strides, "same");
  h = batchNorm(h, p.stem, stats).relu();
  for (const b of p.blocks) {
    h = tf.depthwiseConv2d(h, b.depthwise.kernel as Tensor4D, b.stride, "same");
    h = batchNorm(h, b.depthwise, stats).relu();
    const [n, height, width, cin] = h.shape;
    // A 1×1 convolution is a matrix multiply over channels; written this way it trains ~2.5× faster on WebGPU.
    const mixed = tf.matMul(h.reshape([n * height * width, cin]), b.pointwise.kernel as Tensor2D);
    h = batchNorm(mixed.reshape([n, height, width, b.pointwise.kernel.shape[1]!]), b.pointwise, stats).relu();
  }
  const pooled = h.mean([1, 2]) as Tensor2D;
  return tf.matMul(pooled, p.head.kernel as Tensor2D).add(p.head.bias);
}

export function l2Normalize(x: Tensor2D): Tensor2D {
  return x.div(x.square().sum(-1, true).add(1e-12).sqrt());
}

/** Move each BN layer's moving averages towards this batch's statistics, then free them. */
export function updateMovingStats(stats: BnStats): void {
  tf.tidy(() => {
    for (const { layer, mean, variance } of stats) {
      layer.movingMean.assign(layer.movingMean.mul(BN_MOMENTUM).add(mean.mul(1 - BN_MOMENTUM)));
      layer.movingVariance.assign(layer.movingVariance.mul(BN_MOMENTUM).add(variance.mul(1 - BN_MOMENTUM)));
    }
  });
  for (const s of stats) tf.dispose([s.mean, s.variance]);
}

/** Embeddings for a batch of normalised log-Mel inputs (inference mode). */
export function embed(p: EncoderParams, inputs: Float32Array, count: number): Tensor2D {
  return tf.tidy(() => l2Normalize(forward(p, tf.tensor4d(inputs, [count, FRAMES, MEL_BINS, 1]), null)));
}

/** Size and cost, for the report and the ESP32 budget. */
export function describeModel(config: ModelConfig): { params: number; macs: number; layers: string[] } {
  const layers: string[] = [];
  let params = 0;
  let macs = 0;
  let [h, w, c]: number[] = [FRAMES, MEL_BINS, 1];
  const { stem } = config;
  h = Math.ceil(h / stem.strides[0]);
  w = Math.ceil(w / stem.strides[1]);
  let p = stem.kernel[0] * stem.kernel[1] * stem.filters + 2 * stem.filters;
  let m = h * w * stem.kernel[0] * stem.kernel[1] * stem.filters;
  layers.push(`stem       ${stem.kernel.join("×")} conv → ${h}×${w}×${stem.filters}  (${p} params, ${(m / 1e6).toFixed(2)}M MACs)`);
  params += p;
  macs += m;
  c = stem.filters;
  config.blocks.forEach((b, i) => {
    h = Math.ceil(h / b.stride);
    w = Math.ceil(w / b.stride);
    p = 9 * c + 2 * c + c * b.filters + 2 * b.filters;
    m = h * w * 9 * c + h * w * c * b.filters;
    layers.push(`block${i}     dw3×3${b.stride > 1 ? "/2" : "  "} + pw → ${h}×${w}×${b.filters}  (${p} params, ${(m / 1e6).toFixed(2)}M MACs)`);
    params += p;
    macs += m;
    c = b.filters;
  });
  p = c * config.embeddingDim + config.embeddingDim;
  layers.push(`head       pool + dense → ${config.embeddingDim}  (${p} params)`);
  params += p;
  macs += c * config.embeddingDim;
  return { params, macs, layers };
}
