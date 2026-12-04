/**
 * Baseline: MFCC + dynamic time warping (DTW) template matching, the classic
 * way to do speaker-dependent isolated-word recognition on small devices
 * (1980s–2000s voice dialling). No training at all: every enrolment
 * recording is kept as a template, and a query is compared to each template
 * after stretching time to line the two up as well as possible.
 *
 * To be fair to it, leading and trailing silence are trimmed first (classic
 * systems used endpoint detection), and the distance is normalised by path length.
 */
import { FRAMES, MEL_BINS, u8ToDb, mfccFromDb } from "../features/logmel.ts";
import type { Clips } from "../corpus/store.ts";
import type { Scorer } from "./metrics.ts";

const COEFFS = 13;

export interface Template {
  frames: number;
  mfcc: Float32Array;
}

export function makeTemplate(features: Uint8Array): Template {
  const db = u8ToDb(features);
  const energy = new Float64Array(FRAMES);
  let max = -Infinity;
  for (let t = 0; t < FRAMES; t++) {
    let e = 0;
    for (let m = 0; m < MEL_BINS; m++) e += 10 ** (db[t * MEL_BINS + m] / 10);
    energy[t] = 10 * Math.log10(e + 1e-12);
    max = Math.max(max, energy[t]);
  }
  let first = 0;
  let last = FRAMES - 1;
  while (first < last && energy[first] < max - 30) first++;
  while (last > first && energy[last] < max - 30) last--;
  const all = mfccFromDb(db, COEFFS);
  return { frames: last - first + 1, mfcc: all.slice(first * COEFFS, (last + 1) * COEFFS) };
}

export function dtwDistance(a: Template, b: Template): number {
  const n = a.frames;
  const m = b.frames;
  let prev = new Float64Array(m + 1).fill(Infinity);
  let curr = new Float64Array(m + 1);
  prev[0] = 0;
  for (let i = 1; i <= n; i++) {
    curr.fill(Infinity);
    for (let j = 1; j <= m; j++) {
      let d = 0;
      for (let c = 0; c < COEFFS; c++) {
        const diff = a.mfcc[(i - 1) * COEFFS + c] - b.mfcc[(j - 1) * COEFFS + c];
        d += diff * diff;
      }
      d = Math.sqrt(d);
      curr[j] = d + Math.min(prev[j - 1], prev[j], curr[j - 1]);
    }
    [prev, curr] = [curr, prev];
  }
  return prev[m] / (n + m);
}

/** Score = −(distance to the nearest template of each word). */
export function dtwScorer(store: Clips): () => Scorer {
  const cache = new Map<number, Template>();
  const template = (i: number) => {
    let t = cache.get(i);
    if (!t) cache.set(i, (t = makeTemplate(store.features(i))));
    return t;
  };
  return () => (enroll, query) => {
    const q = template(query);
    return Float64Array.from(enroll, (clips) => -Math.min(...clips.map((c) => dtwDistance(q, template(c)))));
  };
}
