/**
 * Simulated int8 inference: what accuracy is left once the encoder runs as
 * 8-bit integers on the ESP32?
 *
 * The device can't afford 32-bit floats everywhere, so the exported model will
 * use the standard TensorFlow Lite int8 scheme:
 *
 *   1. Fold batch normalisation into the preceding convolution: BN is a
 *      per-channel multiply-add, so it merges into that layer's weights and a bias.
 *   2. Weights: per output channel, symmetric, scale = max|w| / 127.
 *   3. Activations: per tensor, asymmetric int8 (zero point), with ranges
 *      calibrated on representative dev clips.
 *   4. Biases stay 32-bit (int32 on the device; float here: the error is negligible).
 *
 * Here every quantised value is immediately converted back to float
 * ("fake quantisation"), which reproduces int8 rounding and clipping errors
 * while running on the GPU. Phase 2 checks the real device output against this.
 */
import type { Tensor2D, Tensor4D } from "@tensorflow/tfjs";
import { FRAMES, MEL_BINS } from "../features/logmel.ts";
import { tf } from "./gpu.ts";
import { l2Normalize, namedVariables, type EncoderParams } from "./model.ts";

const BN_EPSILON = 1e-3;

export interface FoldedLayer {
  name: string;
  kind: "conv" | "depthwise" | "pointwise" | "dense";
  /** Same layout as the training kernel. */
  kernelShape: number[];
  kernel: Float32Array;
  bias: Float32Array;
  strides: [number, number];
  relu: boolean;
  /** Per-output-channel int8 weight scales (filled by quantizeWeights). */
  weightScales?: Float32Array;
}

export interface QuantizedModel {
  layers: FoldedLayer[];
  /** Activation range per tensor: index 0 = model input, i + 1 = output of layer i. */
  ranges: { min: number; max: number }[];
}

/** BN folded into float weights. Running this must equal the original inference forward pass. */
export async function foldBatchNorm(p: EncoderParams): Promise<FoldedLayer[]> {
  const v = new Map<string, Float32Array>();
  for (const [name, variable] of namedVariables(p)) v.set(name, (await variable.data()) as Float32Array);
  const layers: FoldedLayer[] = [];

  const fold = (name: string, kind: FoldedLayer["kind"], shape: number[], strides: [number, number]) => {
    const kernel = Float32Array.from(v.get(`${name}/kernel`)!);
    const gamma = v.get(`${name}/gamma`)!;
    const beta = v.get(`${name}/beta`)!;
    const mean = v.get(`${name}/moving_mean`)!;
    const variance = v.get(`${name}/moving_variance`)!;
    const channels = gamma.length;
    const factor = Float32Array.from(gamma, (g, c) => g / Math.sqrt(variance[c] + BN_EPSILON));
    // Output channel is the last kernel dimension for conv/pointwise; for depthwise [3,3,C,1] it is C.
    const channelOf = kind === "depthwise" ? (i: number) => Math.floor(i / shape[3]) % shape[2] : (i: number) => i % channels;
    for (let i = 0; i < kernel.length; i++) kernel[i] *= factor[channelOf(i)];
    const bias = Float32Array.from(beta, (b, c) => b - mean[c] * factor[c]);
    layers.push({ name, kind, kernelShape: shape, kernel, bias, strides, relu: true });
  };

  const { stem } = p.config;
  fold("stem", "conv", [stem.kernel[0], stem.kernel[1], 1, stem.filters], stem.strides);
  let channels = stem.filters;
  p.config.blocks.forEach((b, i) => {
    fold(`block${i}/depthwise`, "depthwise", [3, 3, channels, 1], [b.stride, b.stride]);
    fold(`block${i}/pointwise`, "pointwise", [channels, b.filters], [1, 1]);
    channels = b.filters;
  });
  layers.push({
    name: "head",
    kind: "dense",
    kernelShape: [channels, p.config.embeddingDim],
    kernel: Float32Array.from(v.get("head/kernel")!),
    bias: Float32Array.from(v.get("head/bias")!),
    strides: [1, 1],
    relu: false,
  });
  return layers;
}

/** Per-output-channel symmetric int8 weights; returns layers whose kernels hold the de-quantised values. */
export function quantizeWeights(layers: FoldedLayer[]): FoldedLayer[] {
  return layers.map((l) => {
    const outChannels = l.kind === "depthwise" ? l.kernelShape[2] : l.kernelShape[l.kernelShape.length - 1];
    const channelOf = l.kind === "depthwise" ? (i: number) => Math.floor(i / l.kernelShape[3]) % l.kernelShape[2] : (i: number) => i % outChannels;
    const maxAbs = new Float32Array(outChannels);
    for (let i = 0; i < l.kernel.length; i++) maxAbs[channelOf(i)] = Math.max(maxAbs[channelOf(i)], Math.abs(l.kernel[i]));
    const scales = Float32Array.from(maxAbs, (m) => (m > 0 ? m / 127 : 1));
    const kernel = Float32Array.from(l.kernel, (w, i) => Math.round(w / scales[channelOf(i)]) * scales[channelOf(i)]);
    return { ...l, kernel, weightScales: scales };
  });
}

function fakeQuant(x: tf.Tensor, range: { min: number; max: number }): tf.Tensor {
  // Asymmetric int8: real = scale × (q − zeroPoint), q ∈ [−128, 127]; the range always includes 0.
  const min = Math.min(0, range.min);
  const max = Math.max(0, range.max);
  const scale = (max - min) / 255 || 1;
  const zeroPoint = Math.round(-128 - min / scale);
  return x.div(scale).round().add(zeroPoint).clipByValue(-128, 127).sub(zeroPoint).mul(scale);
}

/**
 * Forward pass with folded (optionally quantised) weights. With `ranges`,
 * every activation tensor is fake-quantised; with `observe`, each tensor's
 * min/max is recorded (for calibration).
 */
export function forwardFolded(layers: FoldedLayer[], input: Tensor4D, ranges?: QuantizedModel["ranges"], observe?: tf.Tensor[][]): tf.Tensor2D {
  // Observed min/max are kept as tensors and read asynchronously later (sync reads crash on WebGPU in Node).
  const record = (i: number, t: tf.Tensor) => observe?.[i]?.push(tf.keep(tf.stack([t.min(), t.max()])));
  let h: tf.Tensor = input;
  record(0, h);
  if (ranges) h = fakeQuant(h, ranges[0]);
  layers.forEach((l, i) => {
    const kernel = tf.tensor(l.kernel, l.kernelShape);
    if (l.kind === "conv") h = tf.conv2d(h as Tensor4D, kernel as Tensor4D, l.strides, "same");
    else if (l.kind === "depthwise") h = tf.depthwiseConv2d(h as Tensor4D, kernel as Tensor4D, l.strides, "same");
    else if (l.kind === "pointwise") {
      const [n, height, width, cin] = (h as Tensor4D).shape;
      h = tf.matMul(h.reshape([n * height * width, cin]), kernel as Tensor2D).reshape([n, height, width, l.kernelShape[1]]);
    } else h = tf.matMul((h as Tensor4D).mean([1, 2]) as Tensor2D, kernel as Tensor2D);
    h = h.add(tf.tensor1d(l.bias));
    if (l.relu) h = h.relu();
    record(i + 1, h);
    if (ranges) h = fakeQuant(h, ranges[i + 1]);
  });
  return l2Normalize(h as Tensor2D);
}

/** Calibrate activation ranges on representative inputs: the mean of per-batch minima and maxima (robust to single outliers). */
export async function calibrate(layers: FoldedLayer[], batches: Float32Array[]): Promise<QuantizedModel["ranges"]> {
  const observe: tf.Tensor[][] = Array.from({ length: layers.length + 1 }, () => []);
  for (const b of batches) {
    tf.tidy(() => {
      forwardFolded(layers, tf.tensor4d(b, [b.length / (FRAMES * MEL_BINS), FRAMES, MEL_BINS, 1]), undefined, observe);
    });
  }
  const ranges: QuantizedModel["ranges"] = [];
  for (const obs of observe) {
    let min = 0;
    let max = 0;
    for (const t of obs) {
      const [lo, hi] = (await t.data()) as Float32Array;
      min += lo / obs.length;
      max += hi / obs.length;
      t.dispose();
    }
    ranges.push({ min, max });
  }
  return ranges;
}

export function weightBytes(layers: FoldedLayer[]): { int8Weights: number; int32Biases: number; scales: number } {
  let w = 0;
  let b = 0;
  let s = 0;
  for (const l of layers) {
    w += l.kernel.length;
    b += l.bias.length * 4;
    s += (l.weightScales?.length ?? 0) * 4;
  }
  return { int8Weights: w, int32Biases: b, scales: s };
}
