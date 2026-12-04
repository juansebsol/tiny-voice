/**
 * Turning episode results into the numbers we publish.
 *
 * For every query we record the best and second-best similarity, and (for
 * known queries) whether the best match was the right word.
 *
 *   closed-set accuracy  best match is right, ignoring rejection (upper bound)
 *   at a false-accept rate (FAR) of 5% / 1%: choose the similarity threshold so
 *   that only 5% / 1% of UNKNOWN queries get accepted, then report for known queries:
 *     correct accept   recognised as the right word          (want high)
 *     substitution     recognised as the WRONG word          (the dangerous error)
 *     false reject     returned "unknown"                    (annoying, but safe)
 *
 * Picking the threshold from the test data itself is the standard way to
 * compare systems ("accuracy at 5% FAR", as in Rusci & Tuytelaars 2023). On
 * the device the threshold is fixed in advance; Phase 2 calibrates it on the
 * dev split and measures how well it transfers.
 */
import { buildPrototype, dot } from "./matcher.ts";
import type { Episode } from "./protocols.ts";

export interface KnownTrial {
  best: number;
  second: number;
  correct: boolean;
}

export interface UnknownTrial {
  best: number;
  second: number;
}

export interface OperatingPoint {
  targetFar: number;
  threshold: number;
  far: number;
  correctAccept: number;
  substitution: number;
  falseReject: number;
}

export interface Summary {
  episodes: number;
  knownQueries: number;
  unknownQueries: number;
  closedSetAccuracy: number;
  /** Equal error rate between rejecting known words and accepting unknown ones (lower is better). */
  eer: number;
  points: OperatingPoint[];
}

/** Scores every query against every enrolled word. Higher = more similar. */
export type Scorer = (enroll: number[][], query: number) => Float64Array;

export function embeddingScorer(embeddings: Float32Array, dim: number): (episode: Episode) => Scorer {
  return (episode) => {
    const prototypes = episode.enroll.map((rows) => buildPrototype(embeddings, dim, rows));
    return (_enroll, query) => Float64Array.from(prototypes, (p) => dot(embeddings, query * dim, p, dim));
  };
}

/** Enrol from one set of embeddings (e.g. clean recordings), query with another (e.g. noisy copies). */
export function crossConditionScorer(enrollEmbeddings: Float32Array, queryEmbeddings: Float32Array, dim: number): (episode: Episode) => Scorer {
  return (episode) => {
    const prototypes = episode.enroll.map((rows) => buildPrototype(enrollEmbeddings, dim, rows));
    return (_enroll, query) => Float64Array.from(prototypes, (p) => dot(queryEmbeddings, query * dim, p, dim));
  };
}

export function runEpisodes(episodes: Episode[], makeScorer: (episode: Episode) => Scorer): { known: KnownTrial[]; unknown: UnknownTrial[] } {
  const known: KnownTrial[] = [];
  const unknown: UnknownTrial[] = [];
  const top2 = (s: Float64Array) => {
    let b = 0;
    let second = -Infinity;
    for (let i = 1; i < s.length; i++) {
      if (s[i] > s[b]) {
        second = s[b];
        b = i;
      } else if (s[i] > second) second = s[i];
    }
    return { b, best: s[b], second };
  };
  for (const ep of episodes) {
    const score = makeScorer(ep);
    for (const q of ep.known) {
      const { b, best, second } = top2(score(ep.enroll, q.clip));
      known.push({ best, second, correct: b === q.word });
    }
    for (const q of ep.unknown) {
      const { best, second } = top2(score(ep.enroll, q));
      unknown.push({ best, second });
    }
  }
  return { known, unknown };
}

export function summarize(episodes: number, known: KnownTrial[], unknown: UnknownTrial[], targetFars: number[]): Summary {
  const closedSetAccuracy = known.filter((k) => k.correct).length / Math.max(1, known.length);
  const unknownScores = unknown.map((u) => u.best).sort((a, b) => b - a);
  const points = targetFars.map((targetFar) => {
    const k = Math.min(unknownScores.length - 1, Math.floor(targetFar * unknownScores.length));
    const threshold = unknownScores.length ? unknownScores[k] : -Infinity;
    const far = unknownScores.filter((s) => s > threshold).length / Math.max(1, unknownScores.length);
    let correct = 0;
    let wrong = 0;
    for (const t of known) {
      if (t.best > threshold) {
        if (t.correct) correct++;
        else wrong++;
      }
    }
    const n = Math.max(1, known.length);
    return { targetFar, threshold, far, correctAccept: correct / n, substitution: wrong / n, falseReject: (known.length - correct - wrong) / n };
  });
  return { episodes, knownQueries: known.length, unknownQueries: unknown.length, closedSetAccuracy, eer: equalErrorRate(known, unknown), points };
}

/** Threshold where "known word not correctly accepted" equals "unknown word accepted". */
function equalErrorRate(known: KnownTrial[], unknown: UnknownTrial[]): number {
  if (!known.length || !unknown.length) return NaN;
  const candidates = [...known.map((k) => k.best), ...unknown.map((u) => u.best)].sort((a, b) => a - b);
  let best = 1;
  for (let i = 0; i < candidates.length; i += Math.max(1, Math.floor(candidates.length / 2000))) {
    const t = candidates[i];
    const miss = known.filter((k) => !(k.best > t && k.correct)).length / known.length;
    const fa = unknown.filter((u) => u.best > t).length / unknown.length;
    best = Math.min(best, Math.max(miss, fa));
  }
  return best;
}

export function formatSummary(name: string, s: Summary): string {
  const pct = (x: number) => `${(100 * x).toFixed(1)}%`.padStart(6);
  const parts = s.points.map((p) => `@FAR ${pct(p.targetFar).trim()}: accept ${pct(p.correctAccept)} subst ${pct(p.substitution)} reject ${pct(p.falseReject)}`);
  return `${name.padEnd(34)} closed-set ${pct(s.closedSetAccuracy)}  EER ${pct(s.eer)}  ${parts.join("  ")}  (${s.knownQueries} known / ${s.unknownQueries} unknown queries, ${s.episodes} episodes)`;
}

/**
 * The device's rule with FIXED settings: accept the best match only if
 * best ≥ threshold AND best − second ≥ margin.
 */
export interface FixedRuleResult {
  threshold: number;
  margin: number;
  far: number;
  correctAccept: number;
  substitution: number;
  falseReject: number;
}

export function applyRule(known: KnownTrial[], unknown: UnknownTrial[], threshold: number, margin: number): FixedRuleResult {
  const accepted = (t: { best: number; second: number }) => t.best >= threshold && t.best - t.second >= margin;
  let correct = 0;
  let wrong = 0;
  for (const k of known) {
    if (!accepted(k)) continue;
    if (k.correct) correct++;
    else wrong++;
  }
  const n = Math.max(1, known.length);
  return {
    threshold,
    margin,
    far: unknown.filter(accepted).length / Math.max(1, unknown.length),
    correctAccept: correct / n,
    substitution: wrong / n,
    falseReject: (known.length - correct - wrong) / n,
  };
}

/** Lowest threshold whose false-accept rate on these unknown queries stays at or below `targetFar` (given a margin). */
export function calibrateThreshold(unknown: UnknownTrial[], targetFar: number, margin: number): number {
  const passing = unknown.filter((u) => u.best - u.second >= margin).map((u) => u.best).sort((a, b) => b - a);
  const allowed = Math.floor(targetFar * unknown.length);
  if (passing.length <= allowed) return -Infinity;
  return passing[allowed] + 1e-6; // strictly above the (allowed+1)-th highest score
}
