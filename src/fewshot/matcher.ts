/**
 * Enrolment and matching: the part that runs on the device after training.
 * No neural-network weights change here. Adding a word only adds one vector
 * to a list.
 *
 * Enrol: embed ~5 recordings of the new name, average the (unit-length)
 *        embeddings and re-normalise. The result is the word's PROTOTYPE.
 * Match: embed the new recording and take the cosine similarity (a dot
 *        product of unit vectors) to every prototype. Accept the best match
 *        only if it is similar enough (threshold) AND clearly better than
 *        the runner-up (margin); otherwise return "unknown". The device never
 *        guesses.
 *
 * The C++ version must do exactly this; test/fewshot.test.ts pins the behaviour down.
 */

export function normalize(v: Float32Array): Float32Array {
  let sum = 0;
  for (const x of v) sum += x * x;
  const inv = 1 / Math.sqrt(sum + 1e-12);
  for (let i = 0; i < v.length; i++) v[i] *= inv;
  return v;
}

/** Prototype = normalise(mean of the given rows of `embeddings` [rows × dim]). */
export function buildPrototype(embeddings: Float32Array, dim: number, rows: readonly number[]): Float32Array {
  const proto = new Float32Array(dim);
  for (const r of rows) for (let d = 0; d < dim; d++) proto[d] += embeddings[r * dim + d];
  return normalize(proto);
}

export function dot(a: Float32Array, aOffset: number, b: Float32Array, dim: number): number {
  let s = 0;
  for (let d = 0; d < dim; d++) s += a[aOffset + d] * b[d];
  return s;
}

export interface Decision {
  status: "recognized" | "unknown";
  /** Index of the best-matching prototype (also reported when rejected, for diagnostics). */
  index: number;
  score: number;
  margin: number;
  reason: "ok" | "low-similarity" | "ambiguous" | "empty-vocabulary";
}

export function decide(scores: ArrayLike<number>, threshold: number, minMargin: number): Decision {
  if (scores.length === 0) return { status: "unknown", index: -1, score: 0, margin: 0, reason: "empty-vocabulary" };
  let best = 0;
  let second = -1;
  for (let i = 1; i < scores.length; i++) {
    if (scores[i] > scores[best]) {
      second = best;
      best = i;
    } else if (second < 0 || scores[i] > scores[second]) second = i;
  }
  const score = scores[best];
  const margin = second < 0 ? score + 1 : score - scores[second];
  if (score < threshold) return { status: "unknown", index: best, score, margin, reason: "low-similarity" };
  if (margin < minMargin) return { status: "unknown", index: best, score, margin, reason: "ambiguous" };
  return { status: "recognized", index: best, score, margin, reason: "ok" };
}
