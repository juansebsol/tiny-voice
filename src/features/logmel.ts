/**
 * The audio front end: 1 second of 16 kHz audio in, a 49 × 40 log-Mel
 * spectrogram out.
 *
 * This file is the specification. The training code and the firmware MUST
 * compute exactly the same numbers. If the device computes features even
 * slightly differently, the encoder sees inputs it never saw in training and
 * accuracy drops without any error message. So:
 *
 *   - every constant lives in FEATURE_SPEC and is stored next to every feature
 *     file and every trained model;
 *   - changing any constant means bumping `version`, which forces features to
 *     be re-extracted and the encoder retrained;
 *   - the C++ port (Phase 2) is tested against golden vectors produced here.
 *
 * Pipeline, per 20 ms step:
 *   int16 PCM → float [-1, 1] → 30 ms periodic Hann window → 512-point FFT →
 *   power spectrum (scaled so a full-scale sine is 0 dB) → 40 triangular Mel
 *   filters → 10·log10 → dB, stored as uint8 in 0.5 dB steps.
 *
 * The encoder never sees absolute dB. `normalizeForModel` makes each clip
 * relative to its loudest frame, so the model doesn't care how loud you spoke
 * or how far you were from the microphone.
 */

export const FEATURE_SPEC = {
  version: "logmel-v1",
  sampleRate: 16000,
  clipSamples: 16000, // 1.0 s
  frameLength: 480, // 30 ms
  frameStep: 320, // 20 ms
  fftSize: 512,
  melBins: 40,
  fMin: 60,
  fMax: 7800,
  /** dB values are clamped to [dbFloor, dbFloor + 255 / dbStepsPerDb]. */
  dbFloor: -110,
  dbStepsPerDb: 2,
  /** Model input: (dB − loudest-frame mean) / modelScaleDb, clamped below at modelFloor. */
  modelScaleDb: 20,
  modelFloor: -4,
} as const;

export type FeatureSpec = typeof FEATURE_SPEC;

export const FRAMES = 1 + Math.floor((FEATURE_SPEC.clipSamples - FEATURE_SPEC.frameLength) / FEATURE_SPEC.frameStep); // 49
export const MEL_BINS = FEATURE_SPEC.melBins; // 40
export const FEATURE_SIZE = FRAMES * MEL_BINS; // 1960

const { frameLength, frameStep, fftSize, melBins, sampleRate } = FEATURE_SPEC;
const SPECTRUM_BINS = fftSize / 2 + 1; // 257

// ---------------------------------------------------------------------------
// Precomputed tables (identical tables are generated for the firmware).

/** Periodic Hann window: w[n] = 0.5 − 0.5·cos(2πn/N). */
export const HANN = (() => {
  const w = new Float64Array(frameLength);
  for (let n = 0; n < frameLength; n++) w[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / frameLength);
  return w;
})();

/** Power normalisation: a full-scale sine centred on a bin gives power 1 (0 dB). */
const POWER_SCALE = (() => {
  let sum = 0;
  for (const v of HANN) sum += v;
  return 4 / (sum * sum);
})();

export const hzToMel = (hz: number) => 2595 * Math.log10(1 + hz / 700);
export const melToHz = (mel: number) => 700 * (10 ** (mel / 2595) - 1);

/**
 * Triangular Mel filters (HTK formula, peak weight 1), stored sparsely:
 * for filter m, weights[m][i] applies to spectrum bin start[m] + i.
 */
export const MEL_FILTERS = (() => {
  const melMin = hzToMel(FEATURE_SPEC.fMin);
  const melMax = hzToMel(FEATURE_SPEC.fMax);
  const edgesHz = Array.from({ length: melBins + 2 }, (_, i) => melToHz(melMin + ((melMax - melMin) * i) / (melBins + 1)));
  const binHz = sampleRate / fftSize;
  const filters: { start: number; weights: Float64Array }[] = [];
  for (let m = 0; m < melBins; m++) {
    const [lo, mid, hi] = [edgesHz[m], edgesHz[m + 1], edgesHz[m + 2]];
    const first = Math.ceil(lo / binHz);
    const last = Math.floor(hi / binHz);
    const weights: number[] = [];
    for (let k = first; k <= last; k++) {
      const f = k * binHz;
      weights.push(f <= mid ? (f - lo) / (mid - lo) : (hi - f) / (hi - mid));
    }
    filters.push({ start: first, weights: Float64Array.from(weights, (w) => Math.max(0, w)) });
  }
  return filters;
})();

// ---------------------------------------------------------------------------
// FFT (iterative radix-2, in place). Small and dependency-free; the device
// uses esp-dsp's FFT, and the golden-vector test compares the two.

const BIT_REVERSE = (() => {
  const bits = Math.log2(fftSize);
  const table = new Uint16Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    let r = 0;
    for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
    table[i] = r;
  }
  return table;
})();
const TWIDDLE_RE = Float64Array.from({ length: fftSize / 2 }, (_, k) => Math.cos((-2 * Math.PI * k) / fftSize));
const TWIDDLE_IM = Float64Array.from({ length: fftSize / 2 }, (_, k) => Math.sin((-2 * Math.PI * k) / fftSize));

function fftInPlace(re: Float64Array, im: Float64Array): void {
  for (let i = 0; i < fftSize; i++) {
    const j = BIT_REVERSE[i];
    if (j > i) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= fftSize; size *= 2) {
    const half = size / 2;
    const step = fftSize / size;
    for (let start = 0; start < fftSize; start += size) {
      for (let k = 0; k < half; k++) {
        const tr = TWIDDLE_RE[k * step];
        const ti = TWIDDLE_IM[k * step];
        const a = start + k;
        const b = a + half;
        const xr = re[b] * tr - im[b] * ti;
        const xi = re[b] * ti + im[b] * tr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

// ---------------------------------------------------------------------------

/**
 * Mel power spectrogram (linear power, not dB) of exactly one clip.
 * Shorter input is zero-padded at the end; longer input is an error, because
 * silently cutting audio is exactly the bug we want to avoid.
 * Returns FRAMES × MEL_BINS values, frame-major.
 */
export function melPower(samples: Float32Array): Float64Array {
  if (samples.length > FEATURE_SPEC.clipSamples) {
    throw new Error(`melPower: got ${samples.length} samples, expected at most ${FEATURE_SPEC.clipSamples}`);
  }
  return melPowerFrames(samples, FRAMES);
}

/** Number of whole frames in a recording of `length` samples (for long noise recordings). */
export const framesIn = (length: number) => (length < frameLength ? 0 : 1 + Math.floor((length - frameLength) / frameStep));

/** Mel power for `frames` frames of any-length audio (zero-padded past the end). */
export function melPowerFrames(samples: Float32Array, frames: number): Float64Array {
  const out = new Float64Array(frames * melBins);
  const re = new Float64Array(fftSize);
  const im = new Float64Array(fftSize);
  const power = new Float64Array(SPECTRUM_BINS);
  for (let t = 0; t < frames; t++) {
    re.fill(0);
    im.fill(0);
    const offset = t * frameStep;
    for (let n = 0; n < frameLength; n++) {
      const i = offset + n;
      re[n] = i < samples.length ? samples[i] * HANN[n] : 0;
    }
    fftInPlace(re, im);
    for (let k = 0; k < SPECTRUM_BINS; k++) power[k] = (re[k] * re[k] + im[k] * im[k]) * POWER_SCALE;
    for (let m = 0; m < melBins; m++) {
      const { start, weights } = MEL_FILTERS[m];
      let acc = 0;
      for (let i = 0; i < weights.length; i++) acc += power[start + i] * weights[i];
      out[t * melBins + m] = acc;
    }
  }
  return out;
}

const DB_MAX = FEATURE_SPEC.dbFloor + 255 / FEATURE_SPEC.dbStepsPerDb; // +17.5 dB
const POWER_EPS = 10 ** (FEATURE_SPEC.dbFloor / 10);

export const powerToDb = (p: number) => Math.min(DB_MAX, Math.max(FEATURE_SPEC.dbFloor, 10 * Math.log10(p + POWER_EPS)));
export const dbToPower = (db: number) => 10 ** (db / 10);

/** dB → uint8 code (0.5 dB steps from −110 dB). */
export const quantizeDb = (db: number) => Math.round((Math.min(DB_MAX, Math.max(FEATURE_SPEC.dbFloor, db)) - FEATURE_SPEC.dbFloor) * FEATURE_SPEC.dbStepsPerDb);
export const dequantizeDb = (q: number) => q / FEATURE_SPEC.dbStepsPerDb + FEATURE_SPEC.dbFloor;

/** One clip → stored uint8 log-Mel features (FEATURE_SIZE bytes). */
export function logMelU8(samples: Float32Array): Uint8Array {
  return powerToU8(melPower(samples));
}

/** Any-length recording → uint8 log-Mel frames (framesIn(length) × MEL_BINS). */
export function logMelFramesU8(samples: Float32Array): Uint8Array {
  return powerToU8(melPowerFrames(samples, framesIn(samples.length)));
}

function powerToU8(p: Float64Array): Uint8Array {
  const out = new Uint8Array(p.length);
  for (let i = 0; i < p.length; i++) out[i] = quantizeDb(powerToDb(p[i]));
  return out;
}

/**
 * dB spectrogram → encoder input. Subtracts the mean dB of the loudest frame,
 * scales by 1/20 and clamps the floor. Written into `out` at `offset` so a
 * whole batch can share one buffer.
 */
export function normalizeForModel(db: ArrayLike<number>, out: Float32Array, offset = 0): void {
  let ref = -Infinity;
  for (let t = 0; t < FRAMES; t++) {
    let sum = 0;
    for (let m = 0; m < MEL_BINS; m++) sum += db[t * MEL_BINS + m];
    ref = Math.max(ref, sum / MEL_BINS);
  }
  const { modelScaleDb, modelFloor } = FEATURE_SPEC;
  for (let i = 0; i < FEATURE_SIZE; i++) out[offset + i] = Math.max(modelFloor, (db[i] - ref) / modelScaleDb);
}

/** uint8 features → dB values. */
export function u8ToDb(q: Uint8Array): Float32Array {
  const out = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) out[i] = dequantizeDb(q[i]);
  return out;
}

/**
 * Classic MFCCs from the dB spectrogram (DCT-II, orthonormal), with cepstral
 * mean normalisation. Used only by the DTW template-matching baseline.
 * Returns FRAMES × count values.
 */
export function mfccFromDb(db: ArrayLike<number>, count = 13): Float32Array {
  const out = new Float32Array(FRAMES * count);
  for (let t = 0; t < FRAMES; t++) {
    for (let c = 0; c < count; c++) {
      let acc = 0;
      for (let m = 0; m < MEL_BINS; m++) acc += db[t * MEL_BINS + m] * Math.cos((Math.PI * c * (m + 0.5)) / MEL_BINS);
      out[t * count + c] = acc * Math.sqrt((c === 0 ? 1 : 2) / MEL_BINS);
    }
  }
  for (let c = 0; c < count; c++) {
    let mean = 0;
    for (let t = 0; t < FRAMES; t++) mean += out[t * count + c];
    mean /= FRAMES;
    for (let t = 0; t < FRAMES; t++) out[t * count + c] -= mean;
  }
  return out;
}
