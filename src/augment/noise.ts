/**
 * Background noise: generated procedurally (no downloads needed), plus
 * optional real recordings that you put in the `noise/` folder.
 *
 * Every generator returns audio normalised to an RMS of 1. The caller then
 * scales it to the level or signal-to-noise ratio (SNR) it wants.
 */
import { readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import type { NoiseType, Split } from "../config.ts";
import { biquad, rms, scaleInPlace } from "../audio/dsp.ts";
import { resample } from "../audio/resample.ts";
import { decodeWav } from "../audio/wav.ts";
import type { Rng } from "../random.ts";

export type ProceduralNoise = Exclude<NoiseType, "file">;

export function generateNoise(type: ProceduralNoise, length: number, sampleRate: number, rng: Rng): Float32Array {
  const out = new Float32Array(length);
  switch (type) {
    case "white": {
      // Equal energy at every frequency: hiss, like an untuned radio.
      for (let i = 0; i < length; i++) out[i] = rng.gaussian();
      break;
    }
    case "pink": {
      // Energy falls by 3 dB per octave. This is closer to natural sounds such
      // as rain or an air vent. The filter is Paul Kellet's "economy" pink filter.
      let b0 = 0, b1 = 0, b2 = 0;
      for (let i = 0; i < length; i++) {
        const w = rng.gaussian();
        b0 = 0.99765 * b0 + w * 0.099046;
        b1 = 0.963 * b1 + w * 0.2965164;
        b2 = 0.57 * b2 + w * 1.0526913;
        out[i] = b0 + b1 + b2 + w * 0.1848;
      }
      break;
    }
    case "brown": {
      // Energy falls by 6 dB per octave: a deep rumble, like traffic or wind.
      // The leaky integrator keeps the signal from drifting away.
      let last = 0;
      for (let i = 0; i < length; i++) {
        last = (last + 0.02 * rng.gaussian()) / 1.02;
        out[i] = last;
      }
      break;
    }
    case "hum": {
      // Mains hum (50 Hz in Europe, 60 Hz in the Americas) and its harmonics,
      // as picked up by cheap electronics, plus a little hiss.
      const f0 = rng.pick([50, 60]);
      const partials = [1, 2, 3, 4, 5].map((h) => ({
        freq: f0 * h,
        amp: rng.uniform(0.2, 1) / h,
        phase: rng.uniform(0, 2 * Math.PI),
      }));
      for (let i = 0; i < length; i++) {
        const t = i / sampleRate;
        let v = 0.05 * rng.gaussian();
        for (const p of partials) v += p.amp * Math.sin(2 * Math.PI * p.freq * t + p.phase);
        out[i] = v;
      }
      break;
    }
    case "fan": {
      // Low-passed pink noise with a slow wobble, like a desk fan or an air conditioner.
      const pink = generateNoise("pink", length, sampleRate, rng);
      const muffled = biquad(pink, sampleRate, "lowpass", rng.uniform(300, 1500));
      const wobbleHz = rng.uniform(0.5, 4);
      const depth = rng.uniform(0.05, 0.3);
      const phase = rng.uniform(0, 2 * Math.PI);
      for (let i = 0; i < length; i++) {
        out[i] = muffled[i]! * (1 + depth * Math.sin((2 * Math.PI * wobbleHz * i) / sampleRate + phase));
      }
      break;
    }
  }
  return normalise(out);
}

function normalise(x: Float32Array): Float32Array {
  const level = rms(x);
  return level > 0 ? scaleInPlace(x, 1 / level) : x;
}

interface NoiseFile {
  name: string;
  samples: Float32Array;
}

/**
 * Real background recordings (for example a kitchen, a TV, or your own room
 * recorded with the Core2). To prevent leakage, every file is cut along its
 * timeline: training uses the first part, validation the middle and testing
 * the end. The same stretch of noise never appears in two splits.
 */
export class NoisePool {
  readonly files: NoiseFile[];
  readonly #bounds: Record<Split, [number, number]>;
  readonly #sampleRate: number;

  constructor(files: NoiseFile[], fractions: Record<Split, number>, sampleRate: number) {
    this.files = files;
    this.#sampleRate = sampleRate;
    const a = fractions.training;
    const b = a + fractions.validation;
    this.#bounds = { training: [0, a], validation: [a, b], testing: [b, 1] };
  }

  /**
   * Loads every .wav under `directory`, recursively. A file is skipped when
   * its share for the smallest split would be shorter than one window.
   */
  static load(directory: string, sampleRate: number, windowSamples: number, fractions: Record<Split, number>): NoisePool {
    const files: NoiseFile[] = [];
    const smallestShare = Math.min(...Object.values(fractions));
    let walk: string[] = [];
    try {
      walk = listWavFiles(directory);
    } catch {
      return new NoisePool([], fractions, sampleRate); // folder missing: procedural noise only
    }
    for (const file of walk) {
      try {
        const { info, samples } = decodeWav(readFileSync(file));
        const audio = resample(samples, info.sampleRate, sampleRate);
        if (audio.length * smallestShare < windowSamples) {
          console.warn(`  noise: skipping ${file} (too short; needs >= ${(windowSamples / sampleRate / smallestShare).toFixed(0)} s)`);
          continue;
        }
        files.push({ name: path.relative(directory, file), samples: audio });
      } catch (error) {
        console.warn(`  noise: skipping ${file} (${(error as Error).message})`);
      }
    }
    return new NoisePool(files, fractions, sampleRate);
  }

  get size(): number {
    return this.files.length;
  }

  /** A random `length`-sample excerpt, taken from the part of a file that belongs to `split`. */
  segment(split: Split, length: number, rng: Rng): { samples: Float32Array; file: string; offsetSeconds: number } {
    const file = rng.pick(this.files);
    const [from, to] = this.#bounds[split];
    const start = Math.floor(from * file.samples.length);
    const end = Math.floor(to * file.samples.length) - length;
    const offset = rng.int(start, Math.max(start, end));
    const samples = normalise(file.samples.slice(offset, offset + length));
    return { samples, file: file.name, offsetSeconds: offset / this.#sampleRate };
  }
}

function listWavFiles(directory: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(directory)) {
    const full = path.join(directory, entry);
    if (statSync(full).isDirectory()) out.push(...listWavFiles(full));
    else if (entry.toLowerCase().endsWith(".wav")) out.push(full);
  }
  return out.sort();
}
