/**
 * The Core2 app's audio pipeline, in TypeScript: recording → embedding.
 *
 * Mirrors firmware/src/main.cpp step for step, so tools on the Mac (the
 * playground, evaluating Core2 recordings) treat audio exactly the way the
 * device does:
 *
 *   1. Record 1.5 s of 16 kHz int16 audio (room to start talking a little late).
 *   2. Pick the loudest 1 s window (tv::loudestWindowStart).
 *   3. log-Mel front end → 49 × 40 uint8 features (tv::logMelU8).
 *   4. int8 encoder → 64 numbers of length 1 (tv::embed; bit-identical, see engine.ts).
 *
 * Step 3 runs in float64 here and float32 on the device. On the test signals
 * that changes at most 7 of 1,960 feature values by one 0.5 dB step, and the
 * embedding cosine stays at 0.9999 (npm run device:test).
 */
import { FEATURE_SPEC, logMelU8 } from "../features/logmel.ts";
import { normalize } from "../fewshot/matcher.ts";
import { runDeviceModel, type DeviceModel } from "./engine.ts";

const { sampleRate, clipSamples, frameStep } = FEATURE_SPEC;

/** kRecordSamples in main.cpp: 1.5 s at 16 kHz. */
export const RECORD_SAMPLES = Math.round(1.5 * sampleRate);
/** kMinTakeConsistency: an enrolment take less similar than this to the others is re-recorded. */
export const MIN_TAKE_CONSISTENCY = 0.55;
/** kConfusableSimilarity: warn when a new name's prototype is this close to an existing one. */
export const CONFUSABLE_SIMILARITY = 0.85;
/** kEnrolTakes: 8 recordings per word (3 / 5 / 8 takes accept the right word 83.1% / 86.0% / 88.0% of the time on real speakers, false accepts unchanged; `npm run device:takes`). */
export const ENROL_TAKES = 8;

/** Start of the loudest 1 s window, by energy per 20 ms hop (tv::loudestWindowStart). */
export function loudestWindowStart(audio: Int16Array): number {
  if (audio.length <= clipSamples) return 0;
  const hops = Math.min(Math.floor(audio.length / frameStep), 1024);
  const windowHops = clipSamples / frameStep; // 50
  const energy = new Float64Array(hops);
  for (let h = 0; h < hops; h++) {
    let e = 0;
    for (let n = 0; n < frameStep; n++) {
      const v = audio[h * frameStep + n];
      e += v * v; // exact in float64, as in the C++ double
    }
    energy[h] = e;
  }
  let best = -1;
  let sum = 0;
  let bestStart = 0;
  for (let h = 0; h < hops; h++) {
    sum += energy[h];
    if (h >= windowHops) sum -= energy[h - windowHops];
    if (h + 1 >= windowHops && sum > best) {
      best = sum;
      bestStart = (h + 1 - windowHops) * frameStep;
    }
  }
  return Math.min(bestStart, audio.length - clipSamples);
}

/** Float samples in [-1, 1] → int16, as a microphone delivers them. */
export const toInt16 = (x: Float32Array) => Int16Array.from(x, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32767))));

export interface Analysis {
  /** Sample where the chosen 1 s window starts (0–8000 for a 1.5 s recording). */
  windowStart: number;
  /** 49 frames × 40 Mel bands, 0.5 dB steps from −110 dB. */
  features: Uint8Array;
  /** 64 numbers, length 1: the "fingerprint" of what was said. */
  embedding: Float32Array;
  /** Peak level of the recording, 0–1 of full scale. */
  peak: number;
  ms: { frontend: number; encoder: number };
}

/** recording (int16, 16 kHz) → features → embedding, exactly as the Core2 app does it. */
export function analyzeRecording(model: DeviceModel, recording: Int16Array): Analysis {
  let peak = 0;
  for (const v of recording) peak = Math.max(peak, Math.abs(v));
  const t0 = performance.now();
  const windowStart = loudestWindowStart(recording);
  const clip = Float32Array.from(recording.subarray(windowStart, windowStart + clipSamples), (v) => v / 32768);
  const features = logMelU8(clip);
  const t1 = performance.now();
  const embedding = runDeviceModel(model, features);
  const t2 = performance.now();
  return { windowStart, features, embedding, peak: peak / 32768, ms: { frontend: t1 - t0, encoder: t2 - t1 } };
}

/** For each take, its similarity to the mean of the other takes (tv::takeConsistency). */
export function takeConsistency(embeddings: readonly Float32Array[]): number[] {
  const dim = embeddings[0].length;
  return embeddings.map((e, i) => {
    const others = new Float32Array(dim);
    embeddings.forEach((o, j) => {
      if (j !== i) for (let d = 0; d < dim; d++) others[d] += o[d];
    });
    normalize(others);
    let s = 0;
    for (let d = 0; d < dim; d++) s += e[d] * others[d];
    return s;
  });
}

export { sampleRate as DEVICE_SAMPLE_RATE };
