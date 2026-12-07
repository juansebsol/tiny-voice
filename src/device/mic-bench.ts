/**
 * The Core2 microphone test: what to say, and how it is scored. Pure functions, no device.
 * `npm run device:mic-test` collects the recordings, `npm run device:mic-score` reports.
 *
 * It measures what the Core2 does in real use: its own microphone, front end and encoder make every
 * fingerprint (the `emb` serial command), and only the 64 numbers come to the Mac. No audio is kept.
 *
 *   teach  every taught word 8 times in a row, as on the Core2: a too-quiet take is taken again and
 *          the least consistent take is redone, exactly like teach() in firmware/src/main.cpp.
 *   use    afterwards, the taught words again (6 each) mixed at random with words that were never
 *          taught (3 each), never the same word twice in a row. Nothing is shown while recording,
 *          so the test is blind.
 *   far / noise / guest   optional: the same kind of mix from across the room, with a TV or music
 *          playing, or spoken by someone else (against your taught words).
 *
 * Scoring is the Core2's: all taught words at once, the default rule from model.json.
 */
import { decide, normalize, type Decision } from "../fewshot/matcher.ts";
import { Rng } from "../random.ts";
import { ENROL_TAKES, MIN_TAKE_CONSISTENCY, takeConsistency } from "./pipeline.ts";

/** Names a home device might get: two invented ones, room/device names, and a hard pair (turn on / turn off). */
export const TAUGHT = [
  "jabba-dabba", "zorblax", "bedroom lights", "desk lamp", "tower fan", "heater",
  "coffee machine", "television", "music", "kitchen", "turn on", "turn off",
] as const;
/** Never taught: should come out "not sure". Two are near misses (bathroom lights, chicken). */
export const UNTAUGHT = ["banana", "window", "hello", "seven", "garden", "pizza", "computer", "yellow", "bathroom lights", "chicken"] as const;

export const TEACH_TAKES = ENROL_TAKES;
/** tooQuiet in the firmware: a teaching take quieter than this (peak, 0–1) is taken again. */
export const MIN_TEACH_PEAK = 0.01;

export type QueryPhase = "use" | "far" | "noise" | "guest";
export const QUERY_PHASES: readonly QueryPhase[] = ["use", "far", "noise", "guest"];
export const PHASES: Record<QueryPhase, { title: string; taught: number; untaught: number; setup: string }> = {
  use: { title: "Quiet room, arm's length", taught: 6, untaught: 3, setup: "Sit where you taught the words, about 50 cm (an arm's length) from the Core2, in a quiet room." },
  far: { title: "Across the room", taught: 3, untaught: 2, setup: "Stand 2 to 3 m from the Core2 and speak in your normal voice (don't raise it)." },
  noise: { title: "TV or music playing", taught: 3, untaught: 2, setup: "Back at arm's length, with a TV, radio or music playing at a normal listening volume." },
  guest: { title: "Someone else speaks", taught: 3, untaught: 2, setup: "Someone else sits at arm's length and says the words; they use your taught words, not their own." },
};

export interface Prompt {
  index: number;
  word: string;
  taught: boolean;
}

/** The prompts of a phase, in a fixed random order (the same every run, so a stopped test resumes). */
export function phasePlan(phase: QueryPhase): Prompt[] {
  const spec = PHASES[phase];
  const items: Omit<Prompt, "index">[] = [];
  for (const word of TAUGHT) for (let k = 0; k < spec.taught; k++) items.push({ word, taught: true });
  for (const word of UNTAUGHT) for (let k = 0; k < spec.untaught; k++) items.push({ word, taught: false });
  // Shuffle, then take the next prompt that isn't the word just said (never the same word twice in a row).
  const pool = new Rng(2026 + QUERY_PHASES.indexOf(phase)).shuffle(items);
  const order: Omit<Prompt, "index">[] = [];
  while (pool.length) {
    const next = pool.findIndex((p) => p.word !== order.at(-1)?.word);
    order.push(pool.splice(Math.max(next, 0), 1)[0]);
  }
  return order.map((p, index) => ({ index, ...p }));
}

/** Serial-safe label for a word (the firmware splits on spaces and shows "_" as a space). */
export const wordLabel = (word: string) => word.replace(/\s+/g, "_");

export interface DeviceEmbedding {
  label: string;
  /** Peak level of the 1.5 s recording, 0–1 of full scale. */
  peak: number;
  frontendMs: number;
  encoderMs: number;
  embedding: Float32Array;
}

/** "EMB <label> <peak> <frontend ms> <encoder ms> <64 comma-separated numbers>" from the firmware's `emb` command. */
export function parseEmbLine(line: string): DeviceEmbedding {
  const parts = line.trim().split(" ");
  if (parts[0] !== "EMB" || parts.length !== 6) throw new Error(`Not an EMB line: ${line.slice(0, 80)}`);
  const values = parts[5].split(",").map(Number);
  if (values.length !== 64 || values.some((v) => !Number.isFinite(v))) throw new Error(`EMB line without 64 numbers: ${line.slice(0, 80)}`);
  return { label: parts[1], peak: Number(parts[2]), frontendMs: Number(parts[3]), encoderMs: Number(parts[4]), embedding: Float32Array.from(values) };
}

// ---------------------------------------------------------------------------
// What is saved (one JSON object per line). Fingerprints and levels only, never audio.

export interface TeachRecord {
  type: "teach";
  word: string;
  /** The 8 takes the Core2 would keep, after redoing inconsistent ones. */
  takes: number[][];
  consistency: number[];
  /** Takes redone because they didn't match the others. */
  redone: number;
  /** Takes taken again because they were too quiet. */
  quietRetakes: number;
  peaks: number[];
  ms: { frontend: number[]; encoder: number[] };
  at: string;
}

export interface QueryRecord {
  type: "query";
  phase: QueryPhase;
  index: number;
  word: string;
  taught: boolean;
  embedding: number[];
  peak: number;
  ms: { frontend: number; encoder: number };
  at: string;
}

export type MicRecord = TeachRecord | QueryRecord;

export function parseRecords(jsonl: string): MicRecord[] {
  return jsonl.split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l) as MicRecord);
}

/** Teaching on the Core2: which take to redo after 8 (the least consistent, if below the limit), or -1. */
export function takeToRedo(takes: readonly Float32Array[]): { index: number; consistency: number[] } {
  const consistency = takeConsistency(takes);
  let worst = 0;
  for (let i = 1; i < consistency.length; i++) if (consistency[i] < consistency[worst]) worst = i;
  return { index: consistency[worst] < MIN_TAKE_CONSISTENCY ? worst : -1, consistency };
}

// ---------------------------------------------------------------------------
// Scoring

/** tv::buildPrototype: the normalised mean of the first `takes` takes of each taught word. */
export function prototypes(teach: readonly TeachRecord[], takes = TEACH_TAKES): Map<string, Float32Array> {
  const out = new Map<string, Float32Array>();
  for (const t of teach) {
    const sum = new Float32Array(64);
    for (const take of t.takes.slice(0, takes)) for (let d = 0; d < 64; d++) sum[d] += take[d];
    out.set(t.word, normalize(sum));
  }
  return out;
}

export interface Outcome {
  query: QueryRecord;
  decision: Decision;
  /** The word the Core2 would answer with, or null for "not sure". */
  answer: string | null;
  /** The closest taught word, whatever the rule says. */
  closest: string;
  /** Similarity to the right word's prototype (taught words only). */
  rightScore: number | null;
}

export function score(protos: Map<string, Float32Array>, queries: readonly QueryRecord[], threshold: number, margin: number): Outcome[] {
  const words = [...protos.keys()];
  const vectors = [...protos.values()];
  return queries.map((query) => {
    const q = normalize(Float32Array.from(query.embedding));
    const scores = vectors.map((p) => {
      let s = 0;
      for (let d = 0; d < 64; d++) s += q[d] * p[d];
      return s;
    });
    const decision = decide(scores, threshold, margin);
    const right = words.indexOf(query.word);
    return {
      query,
      decision,
      answer: decision.status === "recognized" ? words[decision.index] : null,
      closest: words[decision.index],
      rightScore: query.taught && right >= 0 ? scores[right] : null,
    };
  });
}

export interface Tally {
  taught: number;
  right: number;
  wrong: number;
  notSure: number;
  /** The closest taught word was the right one (no threshold). */
  picked: number;
  untaught: number;
  falseAccepts: number;
}

export function tally(outcomes: readonly Outcome[]): Tally {
  const t: Tally = { taught: 0, right: 0, wrong: 0, notSure: 0, picked: 0, untaught: 0, falseAccepts: 0 };
  for (const o of outcomes) {
    if (o.query.taught) {
      t.taught++;
      if (o.answer === o.query.word) t.right++;
      else if (o.answer) t.wrong++;
      else t.notSure++;
      if (o.closest === o.query.word) t.picked++;
    } else {
      t.untaught++;
      if (o.answer) t.falseAccepts++;
    }
  }
  return t;
}

/** 95% Wilson interval for k successes out of n, as fractions. */
export function wilson(k: number, n: number): [number, number] {
  if (n === 0) return [0, 1];
  const z = 1.96;
  const p = k / n;
  const centre = (p + (z * z) / (2 * n)) / (1 + (z * z) / n);
  const half = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / (1 + (z * z) / n);
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}
