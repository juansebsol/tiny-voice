/**
 * Builds training batches: W random training words × M random recordings of
 * each, every recording freshly augmented. Metric losses need several
 * recordings of the same word in the batch, so batches are drawn word-first
 * rather than clip-first.
 */
import { FEATURE_SIZE } from "../features/logmel.ts";
import type { Clips } from "../corpus/store.ts";
import type { Rng } from "../random.ts";
import type { Augmenter } from "./augment.ts";

export interface Batch {
  inputs: Float32Array;
  /** Index of each row's word in the training-word list (for the softmax loss). */
  labels: Int32Array;
  words: number;
  clips: number;
}

export class WordSampler {
  readonly clips: Clips;
  /** clipsByLabel[label] = clip indices of training word `label`. */
  readonly clipsByLabel: number[][];
  readonly words: string[];
  readonly #all: number[];

  constructor(clips: Clips, words: string[]) {
    this.clips = clips;
    this.words = words;
    const label = new Map(words.map((w, i) => [w, i]));
    this.clipsByLabel = words.map(() => []);
    for (let i = 0; i < clips.count; i++) {
      const l = label.get(clips.index.words[clips.index.word[i]]);
      if (l !== undefined) this.clipsByLabel[l].push(i);
    }
    const thin = words.filter((_, l) => this.clipsByLabel[l].length < 2);
    if (thin.length) throw new Error(`Training words with fewer than 2 clips: ${thin.slice(0, 10).join(", ")}`);
    this.#all = this.clipsByLabel.flat();
  }

  /** A random training clip (used as a babble talker). */
  randomClip(rng: Rng): Uint8Array {
    return this.clips.features(this.#all[Math.floor(rng.next() * this.#all.length)]);
  }

  batch(words: number, clipsPerWord: number, rng: Rng, augmenter: Augmenter, strength = 1): Batch {
    const inputs = new Float32Array(words * clipsPerWord * FEATURE_SIZE);
    const labels = new Int32Array(words * clipsPerWord);
    const chosen = rng.shuffle(this.words.map((_, i) => i)).slice(0, words);
    let row = 0;
    for (const label of chosen) {
      const pool = this.clipsByLabel[label];
      const picks = pool.length <= 64 ? rng.shuffle(pool).slice(0, clipsPerWord) : pickDistinct(pool, clipsPerWord, rng);
      for (let k = 0; k < clipsPerWord; k++) {
        const clip = picks[k % picks.length];
        augmenter.apply(this.clips.features(clip), rng, inputs, row * FEATURE_SIZE, strength);
        labels[row++] = label;
      }
    }
    return { inputs, labels, words, clips: clipsPerWord };
  }
}

function pickDistinct(pool: number[], n: number, rng: Rng): number[] {
  const out = new Set<number>();
  while (out.size < n) out.add(pool[Math.floor(rng.next() * pool.length)]);
  return [...out];
}
