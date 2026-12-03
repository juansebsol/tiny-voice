/**
 * Small digital signal processing (DSP) helpers. All audio here is a
 * Float32Array of samples in [-1, 1].
 *
 * dBFS means "decibels relative to full scale". 0 dBFS is the loudest value a
 * 16-bit file can hold. -6 dB is about half the amplitude, and -20 dB is one
 * tenth.
 */

export const dbToGain = (db: number): number => 10 ** (db / 20);
export const gainToDb = (gain: number): number => 20 * Math.log10(Math.max(gain, 1e-12));

/** Root-mean-square level: a measure of perceived loudness that is better than the peak. */
export function rms(x: Float32Array, start = 0, end = x.length): number {
  if (end <= start) return 0;
  let sum = 0;
  for (let i = start; i < end; i++) sum += x[i]! * x[i]!;
  return Math.sqrt(sum / (end - start));
}

export function peak(x: Float32Array): number {
  let p = 0;
  for (let i = 0; i < x.length; i++) p = Math.max(p, Math.abs(x[i]!));
  return p;
}

export function scaleInPlace(x: Float32Array, gain: number): Float32Array {
  for (let i = 0; i < x.length; i++) x[i]! *= gain;
  return x;
}

/** Adds `b × gain` into `a`, starting at `offset` in `a`. */
export function mixInto(a: Float32Array, b: Float32Array, gain = 1, offset = 0): void {
  const n = Math.min(b.length, a.length - offset);
  for (let i = 0; i < n; i++) a[offset + i]! += b[i]! * gain;
}

/**
 * Removes leading and trailing silence. The signal is cut into 10 ms frames.
 * A frame counts as "speech" when its level is within `thresholdDb` of the
 * loudest frame. A little padding is kept so that soft consonants such as the
 * "f" in "fan" are not clipped off.
 */
export function trimSilence(
  x: Float32Array,
  sampleRate: number,
  { thresholdDb = -50, frameSeconds = 0.01, padSeconds = 0.03 } = {},
): Float32Array {
  const frame = Math.max(1, Math.round(frameSeconds * sampleRate));
  const frames = Math.ceil(x.length / frame);
  const levels = new Float32Array(frames);
  for (let f = 0; f < frames; f++) levels[f] = rms(x, f * frame, Math.min(x.length, (f + 1) * frame));
  const loudest = peak(levels);
  if (loudest === 0) return new Float32Array(0);
  const threshold = loudest * dbToGain(thresholdDb);
  let first = 0;
  while (levels[first]! < threshold) first++;
  let last = frames - 1;
  while (levels[last]! < threshold) last--;
  const pad = Math.round(padSeconds * sampleRate);
  const start = Math.max(0, first * frame - pad);
  const end = Math.min(x.length, (last + 1) * frame + pad);
  return x.slice(start, end);
}

/**
 * Second-order IIR ("biquad") filter, using the formulas from Robert
 * Bristow-Johnson's Audio EQ Cookbook. A high-pass filter removes rumble below
 * `frequency`. A low-pass filter removes hiss above it. Together they imitate
 * the limited frequency range of a cheap MEMS microphone.
 */
export function biquad(
  x: Float32Array,
  sampleRate: number,
  type: "lowpass" | "highpass",
  frequency: number,
  q = Math.SQRT1_2,
): Float32Array {
  const w0 = (2 * Math.PI * frequency) / sampleRate;
  const cos = Math.cos(w0);
  const alpha = Math.sin(w0) / (2 * q);
  const [b0, b1, b2] =
    type === "lowpass" ? [(1 - cos) / 2, 1 - cos, (1 - cos) / 2] : [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2];
  const a0 = 1 + alpha;
  const a1 = -2 * cos;
  const a2 = 1 - alpha;

  const y = new Float32Array(x.length);
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) {
    const x0 = x[i]!;
    const y0 = (b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
    y[i] = y0;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
  }
  return y;
}

/** Full linear convolution (output length = x.length + h.length - 1). Used to apply room reverb. */
export function convolve(x: Float32Array, h: Float32Array): Float32Array {
  const y = new Float32Array(x.length + h.length - 1);
  for (let i = 0; i < x.length; i++) {
    const xi = x[i]!;
    if (xi === 0) continue;
    for (let j = 0; j < h.length; j++) y[i + j]! += xi * h[j]!;
  }
  return y;
}
