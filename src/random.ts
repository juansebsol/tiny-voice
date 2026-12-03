/**
 * Seeded pseudo-random numbers.
 *
 * `Math.random()` cannot be seeded, so every run would produce a different
 * dataset. Here, the same seed always produces the same sequence on every
 * machine, which makes the whole dataset reproducible from
 * `config/commands.json` alone.
 *
 * mulberry32 is tiny and fast. It is fine for audio augmentation, but it is
 * not suitable for cryptography.
 */

/** FNV-1a: hashes any string to a 32-bit unsigned integer. */
export function hashString(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/**
 * Derives an independent seed from several parts, for example
 * `seedFrom(1337, "lights_on.af_heart.r0007")`. Each sample gets its own seed,
 * so a sample comes out the same whatever order samples are generated in.
 * That is what makes resuming safe.
 */
export function seedFrom(...parts: Array<string | number>): number {
  return hashString(parts.join("|"));
}

export class Rng {
  #state: number;

  constructor(seed: number) {
    this.#state = seed >>> 0;
  }

  /** Uniform float in [0, 1). */
  next(): number {
    this.#state = (this.#state + 0x6d2b79f5) >>> 0;
    let t = this.#state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  uniform(min: number, max: number): number {
    return min + (max - min) * this.next();
  }

  /** Uniform float in a `[min, max]` config range. */
  range([min, max]: readonly [number, number]): number {
    return this.uniform(min, max);
  }

  /** Integer in [min, max], both inclusive. */
  int(min: number, max: number): number {
    return min + Math.floor(this.next() * (max - min + 1));
  }

  chance(probability: number): boolean {
    return this.next() < probability;
  }

  pick<T>(items: readonly T[]): T {
    if (items.length === 0) throw new Error("Cannot pick from an empty list");
    return items[Math.floor(this.next() * items.length)]!;
  }

  /** Picks a key with probability proportional to its weight. */
  weighted<K extends string>(weights: Partial<Record<K, number>>): K {
    const entries = Object.entries(weights).filter(([, w]) => (w as number) > 0) as Array<[K, number]>;
    const total = entries.reduce((sum, [, w]) => sum + w, 0);
    if (total <= 0) throw new Error("All weights are zero");
    let r = this.next() * total;
    for (const [key, w] of entries) {
      r -= w;
      if (r < 0) return key;
    }
    return entries[entries.length - 1]![0];
  }

  /** Standard normal sample (mean 0, standard deviation 1), via the Box–Muller transform. */
  gaussian(): number {
    const u1 = 1 - this.next(); // (0, 1], so log() never sees 0
    const u2 = this.next();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }

  /** Returns a shuffled copy (Fisher–Yates). */
  shuffle<T>(items: readonly T[]): T[] {
    const out = [...items];
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1));
      [out[i], out[j]] = [out[j]!, out[i]!];
    }
    return out;
  }
}
