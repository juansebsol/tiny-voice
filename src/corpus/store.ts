/**
 * Feature store: one binary file of uint8 log-Mel spectrograms (FEATURE_SIZE
 * bytes per clip, back to back) plus a JSON index describing each clip.
 *
 * Storing compact features instead of WAVs keeps a 100k-clip corpus at about
 * 200 MB instead of 3.4 GB, and makes training input loading instant.
 * Augmentation happens later, in the Mel-power domain (src/encoder/augment.ts).
 *
 *   corpora/features/<name>.u8     clip features
 *   corpora/features/<name>.json   index (words, speakers, splits, provenance)
 */
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, renameSync, writeFileSync, writeSync } from "node:fs";
import path from "node:path";
import { FEATURE_SIZE, FEATURE_SPEC, MEL_BINS } from "../features/logmel.ts";

export const CORPORA_DIR = "corpora";
export const FEATURES_DIR = path.join(CORPORA_DIR, "features");
export const ARCHIVES_DIR = path.join(CORPORA_DIR, "archives");

export const SOURCE_SPLITS = ["train", "validation", "test"] as const;
export type SourceSplit = (typeof SOURCE_SPLITS)[number];

export interface ClipIndex {
  name: string;
  spec: typeof FEATURE_SPEC;
  source: string;
  license: string;
  created: string;
  words: string[];
  speakers: string[];
  /** Per clip, all the same length. */
  word: number[];
  speaker: number[];
  /** Repetition number of this word by this speaker (Speech Commands "nohash_N"), or -1. */
  rep: number[];
  /** The corpus's own split (Speech Commands: by speaker hash). */
  split: number[];
  file: string[];
  notes: string[];
}

export interface Clips {
  index: ClipIndex;
  data: Buffer;
  count: number;
  features(i: number): Uint8Array;
}

function checkSpec(spec: unknown, what: string): void {
  if (JSON.stringify(spec) !== JSON.stringify(FEATURE_SPEC)) {
    throw new Error(`${what} was extracted with a different feature spec. Re-run its import so it matches src/features/logmel.ts (${FEATURE_SPEC.version}).`);
  }
}

export function loadClips(name: string): Clips {
  const jsonPath = path.join(FEATURES_DIR, `${name}.json`);
  if (!existsSync(jsonPath)) throw new Error(`${jsonPath} not found. Run its import first (see docs/ENCODER.md).`);
  const index = JSON.parse(readFileSync(jsonPath, "utf8")) as ClipIndex;
  checkSpec(index.spec, jsonPath);
  const data = readFileSync(path.join(FEATURES_DIR, `${name}.u8`));
  const count = index.word.length;
  if (data.length !== count * FEATURE_SIZE) throw new Error(`${name}.u8 has ${data.length} bytes, expected ${count * FEATURE_SIZE}`);
  return { index, data, count, features: (i) => data.subarray(i * FEATURE_SIZE, (i + 1) * FEATURE_SIZE) };
}

export class ClipWriter {
  readonly #name: string;
  readonly #fd: number;
  readonly #words = new Map<string, number>();
  readonly #speakers = new Map<string, number>();
  readonly index: Omit<ClipIndex, "created">;

  constructor(name: string, source: string, license: string) {
    mkdirSync(FEATURES_DIR, { recursive: true });
    this.#name = name;
    this.#fd = openSync(path.join(FEATURES_DIR, `${name}.u8.tmp`), "w");
    this.index = { name, spec: FEATURE_SPEC, source, license, words: [], speakers: [], word: [], speaker: [], rep: [], split: [], file: [], notes: [] };
  }

  #intern(map: Map<string, number>, list: string[], key: string): number {
    let id = map.get(key);
    if (id === undefined) {
      id = list.length;
      list.push(key);
      map.set(key, id);
    }
    return id;
  }

  add(features: Uint8Array, meta: { word: string; speaker: string; rep: number; split: SourceSplit; file: string }): void {
    if (features.length !== FEATURE_SIZE) throw new Error(`expected ${FEATURE_SIZE} feature bytes, got ${features.length}`);
    writeSync(this.#fd, features);
    this.index.word.push(this.#intern(this.#words, this.index.words, meta.word));
    this.index.speaker.push(this.#intern(this.#speakers, this.index.speakers, meta.speaker));
    this.index.rep.push(meta.rep);
    this.index.split.push(SOURCE_SPLITS.indexOf(meta.split));
    this.index.file.push(meta.file);
  }

  get count(): number {
    return this.index.word.length;
  }

  finish(): void {
    closeSync(this.#fd);
    const base = path.join(FEATURES_DIR, this.#name);
    writeFileSync(`${base}.json.tmp`, JSON.stringify({ ...this.index, created: new Date().toISOString() }));
    renameSync(`${base}.u8.tmp`, `${base}.u8`);
    renameSync(`${base}.json.tmp`, `${base}.json`);
  }
}

/** Long background-noise recordings, stored as continuous log-Mel frames. */
export interface NoiseIndex {
  spec: typeof FEATURE_SPEC;
  recordings: { name: string; source: string; license: string; startFrame: number; frames: number }[];
}

export interface Noise {
  index: NoiseIndex;
  data: Buffer;
  /** uint8 frames [frames × MEL_BINS] of one recording. */
  frames(i: number): Uint8Array;
}

export function loadNoise(name: string): Noise {
  const jsonPath = path.join(FEATURES_DIR, `${name}.json`);
  const index = JSON.parse(readFileSync(jsonPath, "utf8")) as NoiseIndex;
  checkSpec(index.spec, jsonPath);
  const data = readFileSync(path.join(FEATURES_DIR, `${name}.u8`));
  return {
    index,
    data,
    frames: (i) => {
      const r = index.recordings[i];
      return data.subarray(r.startFrame * MEL_BINS, (r.startFrame + r.frames) * MEL_BINS);
    },
  };
}

export function writeNoise(name: string, recordings: { name: string; source: string; license: string; frames: Uint8Array }[]): void {
  mkdirSync(FEATURES_DIR, { recursive: true });
  const index: NoiseIndex = { spec: FEATURE_SPEC, recordings: [] };
  let start = 0;
  for (const r of recordings) {
    const frames = r.frames.length / MEL_BINS;
    index.recordings.push({ name: r.name, source: r.source, license: r.license, startFrame: start, frames });
    start += frames;
  }
  const base = path.join(FEATURES_DIR, name);
  writeFileSync(`${base}.u8`, Buffer.concat(recordings.map((r) => r.frames)));
  writeFileSync(`${base}.json`, JSON.stringify(index, null, 1));
}
