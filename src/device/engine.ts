/**
 * The device engine, in TypeScript: the exact arithmetic the ESP32 runs.
 *
 * This is the reference the C++ port (firmware/lib/tiny_voice) is checked
 * against, bit for bit. Every operation is defined so that TypeScript and C++
 * produce identical results:
 *
 *   - int8 activations and weights, int32 accumulators: integer maths is exact.
 *   - Requantisation (int32 accumulator → int8) uses one float32 multiplier per
 *     output channel and rounds with floor(x + 0.5). float32 maths in JS is
 *     emulated with Math.fround, which matches C exactly for + − × ÷ √
 *     (IEEE round-to-nearest; the C build must not fuse multiply-adds:
 *     -ffp-contract=off).
 *   - The front-end normalisation, pooling, head and L2 norm run in float32
 *     with a fixed operation order, mirrored in C++.
 *
 * Quantisation scheme (as in TensorFlow Lite int8):
 *   real = scale × (q − zeroPoint)         activations, per tensor, asymmetric
 *   real = scale[c] × q                     weights, per output channel, symmetric
 *   acc  = Σ (qIn − zIn) · qW + biasQ      biasQ = round(bias / (sIn · sW[c]))
 *   qOut = clamp(floor(acc · M[c] + 0.5) + zOut)   M[c] = sIn · sW[c] / sOut
 * ReLU is free: its output range starts at 0, so clamping at the zero point is the ReLU.
 *
 * The network itself (folded BN, layer list, calibrated ranges) comes from
 * src/encoder/quantize.ts.
 */
import { FEATURE_SPEC, FEATURE_SIZE, FRAMES, MEL_BINS } from "../features/logmel.ts";
import type { FoldedLayer, QuantizedModel } from "../encoder/quantize.ts";

const f = Math.fround;

export interface ActivationQuant {
  scale: number; // float32
  zeroPoint: number; // int8 range
}

export interface DeviceConvLayer {
  name: string;
  kind: "conv" | "depthwise" | "pointwise";
  inH: number;
  inW: number;
  inC: number;
  outH: number;
  outW: number;
  outC: number;
  kernelH: number;
  kernelW: number;
  strideH: number;
  strideW: number;
  padTop: number;
  padLeft: number;
  /** int8 weights in the training layout: conv [kh, kw, cin, cout], depthwise [kh, kw, c], pointwise [cin, cout]. */
  weights: Int8Array;
  biasQ: Int32Array;
  /** float32 requantisation multiplier per output channel. */
  multiplier: Float32Array;
  input: ActivationQuant;
  output: ActivationQuant;
}

export interface DeviceModel {
  featureVersion: string;
  input: ActivationQuant;
  layers: DeviceConvLayer[];
  /** Pooling: mean = f(f(sum of (q − z)) × poolScale), poolScale = f(sLast / (H·W)). */
  poolScale: number;
  head: { inC: number; outC: number; weights: Int8Array; scales: Float32Array; bias: Float32Array };
}

function activationQuant(range: { min: number; max: number }): ActivationQuant {
  // Same rule as fakeQuant in quantize.ts: the range always includes 0.
  const min = Math.min(0, range.min);
  const max = Math.max(0, range.max);
  const scale = f((max - min) / 255 || 1);
  return { scale, zeroPoint: Math.round(-128 - min / scale) };
}

/** TensorFlow "same" padding: output = ceil(n / s), padding split with the extra on the bottom/right. */
function samePadding(n: number, k: number, s: number): { out: number; before: number } {
  const out = Math.ceil(n / s);
  const total = Math.max((out - 1) * s + k - n, 0);
  return { out, before: Math.floor(total / 2) };
}

/** Builds the integer model from BN-folded float layers and calibrated activation ranges. */
export function buildDeviceModel(layers: FoldedLayer[], ranges: QuantizedModel["ranges"]): DeviceModel {
  const input = activationQuant(ranges[0]);
  let [h, w, c]: number[] = [FRAMES, MEL_BINS, 1];
  let inQ = input;
  const out: DeviceConvLayer[] = [];
  layers.slice(0, -1).forEach((l, i) => {
    const kind = l.kind as DeviceConvLayer["kind"];
    const [kh, kw] = kind === "pointwise" ? [1, 1] : [l.kernelShape[0], l.kernelShape[1]];
    const outC = kind === "depthwise" ? c : l.kernelShape[l.kernelShape.length - 1];
    const ph = samePadding(h, kh, l.strides[0]);
    const pw = samePadding(w, kw, l.strides[1]);
    const outQ = activationQuant(ranges[i + 1]);
    // Per-output-channel symmetric int8 weights.
    const channelOf = kind === "depthwise" ? (j: number) => j % c : (j: number) => j % outC;
    const maxAbs = new Float64Array(outC);
    for (let j = 0; j < l.kernel.length; j++) maxAbs[channelOf(j)] = Math.max(maxAbs[channelOf(j)], Math.abs(l.kernel[j]));
    const wScale = Float64Array.from(maxAbs, (m) => f(m > 0 ? m / 127 : 1));
    const weights = Int8Array.from(l.kernel, (v, j) => Math.max(-127, Math.min(127, Math.round(v / wScale[channelOf(j)]))));
    const biasQ = Int32Array.from({ length: outC }, (_, oc) => Math.round(l.bias[oc] / (inQ.scale * wScale[oc])));
    const multiplier = Float32Array.from({ length: outC }, (_, oc) => (inQ.scale * wScale[oc]) / outQ.scale);
    out.push({
      name: l.name,
      kind,
      inH: h,
      inW: w,
      inC: c,
      outH: ph.out,
      outW: pw.out,
      outC,
      kernelH: kh,
      kernelW: kw,
      strideH: l.strides[0],
      strideW: l.strides[1],
      padTop: ph.before,
      padLeft: pw.before,
      weights,
      biasQ,
      multiplier,
      input: inQ,
      output: outQ,
    });
    [h, w, c] = [ph.out, pw.out, outC];
    inQ = outQ;
  });
  const head = layers[layers.length - 1];
  const [inC, outC] = head.kernelShape;
  const maxAbs = new Float64Array(outC);
  for (let j = 0; j < head.kernel.length; j++) maxAbs[j % outC] = Math.max(maxAbs[j % outC], Math.abs(head.kernel[j]));
  const scales = Float32Array.from(maxAbs, (m) => (m > 0 ? m / 127 : 1));
  return {
    featureVersion: FEATURE_SPEC.version,
    input,
    layers: out,
    poolScale: f(inQ.scale / (h * w)),
    head: {
      inC,
      outC,
      weights: Int8Array.from(head.kernel, (v, j) => Math.max(-127, Math.min(127, Math.round(v / scales[j % outC])))),
      scales,
      bias: Float32Array.from(head.bias),
    },
  };
}

// ---------------------------------------------------------------------------
// Inference, exactly as on the device.

/** dB code (uint8 features) → normalised model input, in float32 (mirrors tv_normalize in C++). */
export function normalizeF32(features: Uint8Array): Float32Array {
  const db = new Float32Array(FEATURE_SIZE);
  for (let i = 0; i < FEATURE_SIZE; i++) db[i] = f(f(features[i] * 0.5) + FEATURE_SPEC.dbFloor); // exact: halves are representable
  let ref = -Infinity;
  for (let t = 0; t < FRAMES; t++) {
    let sum = 0;
    for (let m = 0; m < MEL_BINS; m++) sum = f(sum + db[t * MEL_BINS + m]);
    ref = Math.max(ref, f(sum / MEL_BINS));
  }
  const out = new Float32Array(FEATURE_SIZE);
  for (let i = 0; i < FEATURE_SIZE; i++) out[i] = Math.max(FEATURE_SPEC.modelFloor, f(f(db[i] - ref) / FEATURE_SPEC.modelScaleDb));
  return out;
}

const roundHalfUp = (x: number) => Math.floor(f(x + 0.5));
const clampI8 = (v: number) => (v < -128 ? -128 : v > 127 ? 127 : v);

export function quantizeInput(x: Float32Array, q: ActivationQuant): Int8Array {
  const out = new Int8Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = clampI8(roundHalfUp(f(x[i] / q.scale)) + q.zeroPoint);
  return out;
}

function requantize(acc: number, multiplier: number, zeroPoint: number): number {
  return clampI8(roundHalfUp(f(f(acc) * multiplier)) + zeroPoint);
}

function runLayer(l: DeviceConvLayer, input: Int8Array): Int8Array {
  const out = new Int8Array(l.outH * l.outW * l.outC);
  const zIn = l.input.zeroPoint;
  const zOut = l.output.zeroPoint;
  if (l.kind === "pointwise") {
    for (let p = 0; p < l.outH * l.outW; p++) {
      for (let oc = 0; oc < l.outC; oc++) {
        let acc = l.biasQ[oc];
        for (let ic = 0; ic < l.inC; ic++) acc += (input[p * l.inC + ic] - zIn) * l.weights[ic * l.outC + oc];
        out[p * l.outC + oc] = requantize(acc, l.multiplier[oc], zOut);
      }
    }
    return out;
  }
  for (let oy = 0; oy < l.outH; oy++) {
    for (let ox = 0; ox < l.outW; ox++) {
      for (let oc = 0; oc < l.outC; oc++) {
        let acc = l.biasQ[oc];
        for (let ky = 0; ky < l.kernelH; ky++) {
          const iy = oy * l.strideH - l.padTop + ky;
          if (iy < 0 || iy >= l.inH) continue; // padding contributes real 0, i.e. (q − z) = 0
          for (let kx = 0; kx < l.kernelW; kx++) {
            const ix = ox * l.strideW - l.padLeft + kx;
            if (ix < 0 || ix >= l.inW) continue;
            const base = (iy * l.inW + ix) * l.inC;
            if (l.kind === "depthwise") {
              acc += (input[base + oc] - zIn) * l.weights[(ky * l.kernelW + kx) * l.inC + oc];
            } else {
              for (let ic = 0; ic < l.inC; ic++) acc += (input[base + ic] - zIn) * l.weights[((ky * l.kernelW + kx) * l.inC + ic) * l.outC + oc];
            }
          }
        }
        out[(oy * l.outW + ox) * l.outC + oc] = requantize(acc, l.multiplier[oc], zOut);
      }
    }
  }
  return out;
}

/** uint8 log-Mel features → 64-d unit-length embedding, exactly as the device computes it. */
export function runDeviceModel(model: DeviceModel, features: Uint8Array): Float32Array {
  let act = quantizeInput(normalizeF32(features), model.input);
  for (const l of model.layers) act = runLayer(l, act);
  const last = model.layers[model.layers.length - 1];
  const positions = last.outH * last.outW;
  const pooled = new Float32Array(last.outC);
  for (let c = 0; c < last.outC; c++) {
    let sum = 0;
    for (let p = 0; p < positions; p++) sum += act[p * last.outC + c] - last.output.zeroPoint;
    pooled[c] = f(f(sum) * model.poolScale);
  }
  const { inC, outC, weights, scales, bias } = model.head;
  const y = new Float32Array(outC);
  for (let c = 0; c < outC; c++) {
    let acc = 0;
    for (let k = 0; k < inC; k++) acc = f(acc + f(pooled[k] * weights[k * outC + c]));
    y[c] = f(f(acc * scales[c]) + bias[c]);
  }
  let ss = 0;
  for (let c = 0; c < outC; c++) ss = f(ss + f(y[c] * y[c]));
  const norm = f(Math.sqrt(f(ss + f(1e-12))));
  for (let c = 0; c < outC; c++) y[c] = f(y[c] / norm);
  return y;
}

/** Bytes the device needs for weights (flash) and activations (RAM). */
export function deviceFootprint(model: DeviceModel): { weightBytes: number; activationBytes: number; largestActivation: number } {
  let weightBytes = model.head.weights.length + model.head.scales.length * 4 + model.head.bias.length * 4;
  let largest = FEATURE_SIZE;
  for (const l of model.layers) {
    weightBytes += l.weights.length + l.biasQ.length * 4 + l.multiplier.length * 4;
    largest = Math.max(largest, l.outH * l.outW * l.outC);
  }
  return { weightBytes, activationBytes: 2 * largest, largestActivation: largest };
}
